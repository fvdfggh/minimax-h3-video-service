"""Warm-chain probe: are a chain's segments really sampled on several cards?

1) warm-up job with continuity off so all four replicas load,
2) then a 4-segment chained series (default continuity, 4 steps),
3) overlap of [render launch, rendered] windows per segment + 链调度 events.
"""

import json
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(r"C:\Users\于玉宇\Desktop\video_service")
DATA = ROOT / "_sandbox_data"
PY = Path(r"C:\Users\于玉宇\Desktop\comfyui\python_embeded\python.exe")
BASE = "http://127.0.0.1:8199"
LOG = ROOT / "_chain_service.log"
TOKEN = time.strftime("%m%d%H%M%S")
LAUNCH = re.compile(r"render: canvas=.*seed=(\d+)")
FINISH = re.compile(r"seg (\d+)/(\d+): rendered in ([\d.]+)s on card (\d+)")

# the console/file encoding on this box is gbk; scheduler events carry "⇒"
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def ok(name, cond, extra=""):
    if not cond:
        raise AssertionError(f"{name} FAILED {extra}")
    print(f"ok  {name}", flush=True)


def ts(value):
    return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()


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
        time.sleep(3)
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


def submit(body):
    status, payload = http("POST", "/v1/generations", body)
    if status not in (200, 201, 202):
        raise AssertionError(f"submit rejected {status}: {payload}")
    return payload["job"]["id"]


allowed = {8787, 8790, 8188}
for port in allowed:
    assert not port_open(port), f"port {port} is in use"
assert not port_open(8199), "port 8199 already in use"
before = snap()

logf = LOG.open("w", encoding="utf-8", errors="replace")
proc = subprocess.Popen(
    [str(PY), "-s", "video_service.py", "--port", "8199", "--data-dir", str(DATA),
     "--devices", "cuda:0,cuda:1,cuda:2,cuda:3", "--log-level", "INFO"],
    cwd=str(ROOT), stdout=logf, stderr=subprocess.STDOUT,
)


def cleanup():
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)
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
            raise AssertionError("service exited:\n" + LOG.read_text(
                encoding="utf-8", errors="replace")[-4000:])
        try:
            status, health = http("GET", "/v1/health", timeout=5)
            if status == 200:
                break
        except OSError:
            pass
        time.sleep(2)
    ok("service up", health is not None)
    ok("four replicas", health["devices"] == ["cuda:0", "cuda:1", "cuda:2", "cuda:3"])

    # warm every replica: four independent chains, one step
    warm = {
        "kind": "series", "width": 64, "height": 64, "num_frames": 17,
        "steps": 1, "seed": 800, "continuity": {"enabled": False},
        "segments": [{"prompt": f"warm4 {TOKEN} {i}"} for i in range(4)],
    }
    jw = submit(warm)
    jw = wait_job(jw)
    ok("warm-up succeeded", jw["status"] == "succeeded", jw.get("error"))
    ok("warm-up bound all cards", jw["result"]["meta"]["scheduling"]["cards"] == [0, 1, 2, 3],
       jw["result"]["meta"]["scheduling"])
    print("warm-up done, four replicas resident", flush=True)

    body = {
        "kind": "series", "width": 64, "height": 64, "num_frames": 39,
        "steps": 4, "seed": 900,
        # "continue" is the per-step wavefront; the default "guide" makes a
        # pinned segment wait for the upstream's *finished* pass-1 latent
        "continuity": {"mode": "continue", "x0_lag": 1},
        "segments": [{"prompt": f"warm-chain {TOKEN} {i}"} for i in range(4)],
    }
    jc = submit(body)
    started = time.time()
    jc = wait_job(jc)
    wall = time.time() - started
    ok("warm chain succeeded", jc["status"] == "succeeded", jc.get("error"))
    sched = jc["result"]["meta"]["scheduling"]
    print("chain scheduling:", json.dumps(sched), flush=True)
    ok("chain used all four cards", sched["cards"] == [0, 1, 2, 3], sched)

    ok("chain is one dependency chain", sched["chains"] == [[0, 1, 2, 3]], sched)
    cont = jc["result"]["meta"]["continuity"]
    ok("continue wavefront honoured", cont["mode"] == "continue" and cont["x0_lag"] == 1, cont)

    rows = events(jc["id"])
    messages = [(e.get("ts"), str(e.get("message", ""))) for e in rows
                if e.get("type") == "log"]
    for _stamp, line in messages:
        if "链" in line or "卡" in line:
            print("  evt:", line, flush=True)
    joined = [line for _stamp, line in messages if "并入卡" in line]
    ok("chain dynamically joined extra cards", len(joined) >= 2, joined)

    # launch/finish both come from ctx.log_line: the job event stream carries
    # them with a full-precision ts (the service log has second resolution)
    launches, finishes = {}, {}
    for stamp, message in messages:
        found = FINISH.search(message)
        if found:
            seg, _total, secs, card = found.groups()
            finishes[int(seg)] = (float(secs), int(card), ts(stamp))
            continue
        found = LAUNCH.search(message)
        if found:
            launches[int(found.group(1))] = ts(stamp)
    ok("four launches logged", len(launches) == 4, launches)

    windows = []
    for seg in sorted(finishes):
        secs, card, end = finishes[seg]
        seed = 900 + seg - 1
        start = launches.get(seed, end - secs)
        windows.append((seg, card, start, end))
        print(f"  seg {seg}/4 card {card} "
              f"[{datetime.fromtimestamp(start):%H:%M:%S} -> "
              f"{datetime.fromtimestamp(end):%H:%M:%S}] {secs:.1f}s", flush=True)
    overlaps = [(a[0], b[0]) for i, a in enumerate(windows) for b in windows[i + 1:]
                if a[1] != b[1] and a[2] < b[3] and b[2] < a[3]]
    ok("chain segments overlapped on different cards", bool(overlaps), overlaps)
    ok("every segment on its own card",
       len({w[1] for w in windows}) == 4, [w[1] for w in windows])
    print(f"warm chain wall {wall:.1f}s | overlaps {overlaps}", flush=True)

    print("ALL_OK", flush=True)
finally:
    cleanup()
    print("cleanup: 8199 open =", port_open(8199),
          "| forbidden ports =", [p for p in allowed if port_open(p)],
          "| leftovers =", sorted(snap() - before), flush=True)
