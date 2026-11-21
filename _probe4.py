"""4-replica run: service on 8199 / _sandbox_data, cuda:0..3.

A) 4-segment chained series (default continuity): one chain, segments hop cards.
B) 8-segment series with continuity disabled: eight independent chains, so all
   four replicas sample concurrently.

Sandbox data is removed afterwards; the transcript and the service log are kept.
"""

import json
import re
import shutil
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(r"C:\Users\于玉宇\Desktop\video_service")
DATA = ROOT / "_sandbox_data"
PY = Path(r"C:\Users\于玉宇\Desktop\comfyui\python_embeded\python.exe")
BASE = "http://127.0.0.1:8199"
LOG = ROOT / "_fourcard_service.log"
TOKEN = time.strftime("%m%d%H%M%S")
RENDER = re.compile(r"seg (\d+)/(\d+): rendered in ([\d.]+)s on card (\d+)")

opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def ok(name, cond, extra=""):
    if not cond:
        raise AssertionError(f"{name} FAILED {extra}")
    print(f"ok  {name}", flush=True)


def http(method, path, body=None, timeout=90):
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(BASE + path, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    try:
        with opener.open(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", "replace")
        try:
            return exc.code, json.loads(raw)
        except ValueError:
            return exc.code, {"raw": raw}


def wait_job(job_id, timeout=1800):
    deadline = time.time() + timeout
    while time.time() < deadline:
        status, payload = http("GET", f"/v1/generations/{job_id}", timeout=30)
        if status != 200:
            raise AssertionError(f"job {job_id} read failed: {status} {payload}")
        job = payload["job"]
        if job.get("status") in ("succeeded", "failed", "cancelled"):
            if job.get("status") != "succeeded":
                print(f"FAILED {job_id}: {job.get('error')}\n"
                      f"{job.get('error_detail') or '(no detail)'}", flush=True)
            return job
        time.sleep(5)
    raise AssertionError(f"job {job_id} did not finish in {timeout}s")


def events(job_id):
    path = DATA / "state" / "events" / f"{job_id}.jsonl"
    out = []
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out


def render_rows(job_id):
    """(segment, seconds, card, end_ts, start_ts) for every finished render."""
    rows = []
    for event in events(job_id):
        if event.get("type") != "log":
            continue
        match = RENDER.search(str(event.get("message", "")))
        if not match:
            continue
        seg, _total, secs, card = match.groups()
        end = datetime.fromisoformat(str(event["ts"]).replace("Z", "+00:00")).timestamp()
        rows.append((int(seg), float(secs), int(card), end, end - float(secs)))
    return sorted(rows)


def snap():
    out = set()
    for sub in ("cache/latents", "cache/bases", "cache/index", "cache/results",
                "cache/segments", "cache/slots", "state/jobs", "state/events",
                "output"):
        root = DATA / sub
        if root.is_dir():
            out.update(str(p.relative_to(DATA)) for p in root.iterdir())
    return out


def port_open(port):
    with socket.socket() as sock:
        sock.settimeout(0.5)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def submit_series(body):
    status, payload = http("POST", "/v1/generations", body)
    if status not in (200, 201, 202):
        raise AssertionError(f"submit rejected {status}: {payload}")
    return payload["job"]["id"]


allowed = {8787, 8790, 8188}
for port in allowed:
    assert not port_open(port), f"port {port} is in use; refusing to run"
assert not port_open(8199), "port 8199 already in use"

before = snap()

logf = LOG.open("w", encoding="utf-8", errors="replace")
proc = subprocess.Popen(
    [str(PY), "-s", "video_service.py", "--port", "8199", "--data-dir", str(DATA),
     "--devices", "cuda:0,cuda:1,cuda:2,cuda:3", "--log-level", "INFO"],
    cwd=str(ROOT), stdout=logf, stderr=subprocess.STDOUT,
)


def stop_proc():
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)


def cleanup():
    stop_proc()
    logf.close()
    for rel in sorted(snap() - before):
        p = DATA / rel
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
        elif p.is_file():
            p.unlink(missing_ok=True)


try:
    deadline = time.time() + 240
    health = None
    while time.time() < deadline:
        if proc.poll() is not None:
            raise AssertionError("service exited during startup:\n" + LOG.read_text(
                encoding="utf-8", errors="replace")[-4000:])
        try:
            status, health = http("GET", "/v1/health", timeout=5)
            if status == 200:
                break
        except OSError:
            pass
        time.sleep(2)
    ok("service up", health is not None)
    ok("four replicas", health["devices"] == ["cuda:0", "cuda:1", "cuda:2", "cuda:3"],
       health["devices"])
    ok("series pipeline", "series" in health["pipelines"], health["pipelines"])

    # ------------------------------------------------- A: chained, default continuity
    chain_body = {
        "kind": "series", "width": 64, "height": 64, "num_frames": 39,
        "steps": 2, "seed": 500,
        "segments": [{"prompt": f"chain4 {TOKEN} {i}"} for i in range(4)],
    }
    ja = submit_series(chain_body)
    t0 = time.time()
    ja = wait_job(ja)
    wall_a = time.time() - t0
    ok("chained job succeeded", ja["status"] == "succeeded", ja.get("error"))
    sched_a = ja["result"]["meta"]["scheduling"]
    print("chained scheduling:", json.dumps(sched_a), flush=True)
    ok("chained is one chain", sched_a["chains"] == [[0, 1, 2, 3]], sched_a)
    ok("chained used all four cards", sched_a["cards"] == [0, 1, 2, 3], sched_a)
    files_a = {f["name"] for f in ja["result"]["files"]}
    need_a = {f"seg_{i + 1:04d}.mp4" for i in range(4)} | {"clip.mp4", "audio.wav"}
    ok("chained files present", need_a <= files_a, sorted(files_a))
    print(f"chained wall {wall_a:.1f}s", flush=True)

    # ------------------------------------------------- B: eight independent chains
    par_body = {
        "kind": "series", "width": 64, "height": 64, "num_frames": 39,
        "steps": 2, "seed": 600, "continuity": {"enabled": False},
        "segments": [{"prompt": f"par4 {TOKEN} {i}"} for i in range(8)],
    }
    jb = submit_series(par_body)
    t0 = time.time()
    jb = wait_job(jb)
    wall_b = time.time() - t0
    ok("parallel job succeeded", jb["status"] == "succeeded", jb.get("error"))
    sched_b = jb["result"]["meta"]["scheduling"]
    print("parallel scheduling:", json.dumps(sched_b), flush=True)
    ok("eight independent chains",
       len(sched_b["chains"]) == 8 and all(len(c) == 1 for c in sched_b["chains"]),
       sched_b)
    ok("parallel used all four cards", sched_b["cards"] == [0, 1, 2, 3], sched_b)
    files_b = {f["name"] for f in jb["result"]["files"]}
    need_b = {f"seg_{i + 1:04d}.mp4" for i in range(8)} | {"clip.mp4", "audio.wav"}
    ok("parallel files present", need_b <= files_b, sorted(files_b))
    with opener.open(f"{BASE}/v1/generations/{jb['id']}/files/clip.mp4", timeout=120) as resp:
        clip_bytes = len(resp.read())
    ok("joined clip non-empty", clip_bytes > 1000, clip_bytes)
    with opener.open(f"{BASE}/v1/generations/{jb['id']}/files/seg_0008.mp4", timeout=120) as resp:
        seg_bytes = len(resp.read())
    ok("last segment non-empty", seg_bytes > 1000, seg_bytes)

    rows = render_rows(jb["id"])
    ok("all eight renders logged", len(rows) == 8, len(rows))
    used = {row[2] for row in rows}
    ok("each card rendered", used == {0, 1, 2, 3}, sorted(used))
    for seg, secs, card, end, start in rows:
        print(f"  seg {seg}/8 {secs:5.1f}s card {card} "
              f"[{datetime.fromtimestamp(start):%H:%M:%S} -> "
              f"{datetime.fromtimestamp(end):%H:%M:%S}]", flush=True)
    overlaps = 0
    for i, a in enumerate(rows):
        for b in rows[i + 1:]:
            if a[2] != b[2] and a[4] < b[3] and b[4] < a[3]:
                overlaps += 1
    ok("renders on different cards overlap", overlaps > 0, overlaps)
    total_render = sum(row[1] for row in rows)
    span = max(row[3] for row in rows) - min(row[4] for row in rows)
    print(f"parallel wall {wall_b:.1f}s | sum render {total_render:.1f}s | "
          f"render span {span:.1f}s | speedup {total_render / span:.2f}x | "
          f"overlapping pairs {overlaps}", flush=True)
    ok("four-way speedup", total_render / span >= 1.5, round(total_render / span, 2))

    print("ALL_OK", flush=True)
finally:
    cleanup()
    problems = [port for port in allowed if port_open(port)]
    leftover = sorted(snap() - before)
    print("cleanup: 8199 open =", port_open(8199),
          "| forbidden ports =", problems,
          "| leftovers =", leftover, flush=True)
