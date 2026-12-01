"""Flow sampling for the H3 audio+video pack, matching ComfyUI numerically.

The sampler runs on the *packed* latent exactly like ``comfy.samplers``: video
and audio are flattened into one ``[B, 1, Nv + Na]`` tensor, so every sigma,
noise draw and step update is applied to both streams at once.  The network
wrapper unpacks the streams, applies H3's audio carry / ``audio_scale``
conversion, and repacks the denoised x0.

``sampler`` / ``scheduler`` names and per-step math mirror the k-diffusion and
UniPC implementations shipped with ComfyUI, including the CONST (flow)
variants selected for H3: ``euler_ancestral`` and ``dpm_2_ancestral`` take the
rectified-flow path, SDE samplers use the half-logSNR conversion, and the
``DISCARD_PENULTIMATE`` rule applies to the UniPC samplers when the schedule
is built from ``steps``.
"""

from __future__ import annotations

import math
import os
from typing import Any, Callable, Optional, Sequence

import torch

from .continuity import VISUAL_COND_TIMESTEP
from .models.dit import set_attention_backend

#: KSampler sampler names accepted by the API (剧本台's list).
SAMPLER_NAMES = (
    "res_multistep", "uni_pc", "uni_pc_bh2", "euler", "euler_ancestral", "heun",
    "dpmpp_2m", "dpmpp_2m_sde", "dpmpp_3m_sde", "dpmpp_sde", "lcm", "ddpm", "lms",
)
#: KSampler scheduler names accepted by the API (剧本台's list).
SCHEDULER_NAMES = (
    "simple", "normal", "karras", "exponential", "sgm_uniform", "ddim_uniform",
    "beta", "linear_quadratic", "kl_optimal",
)
DEFAULT_SAMPLER = "res_multistep"
DEFAULT_SCHEDULER = "simple"

#: ``H3SVC_STEP_X=1``: log the packed sampler state at every step boundary.
#: Instrumentation only -- a per-stream digest, no arithmetic touches the latent.
_STEP_X_HASH = str(os.environ.get("H3SVC_STEP_X", "") or "").strip().lower() not in (
    "", "0", "false", "off", "no")

#: KSampler.calculate_sigmas() adds a step and drops the penultimate sigma
#: for these samplers (only the two UniPC entries are exposed by the API).
DISCARD_PENULTIMATE = frozenset(("dpm_2", "dpm_2_ancestral", "uni_pc", "uni_pc_bh2"))


def normalize_sampler(name: Optional[str]) -> str:
    value = (name or "").strip()
    if value in ("", "跟随一采"):
        return DEFAULT_SAMPLER
    if value not in SAMPLER_NAMES:
        raise ValueError(
            "unsupported sampler {!r}; expected one of {}".format(name, ", ".join(SAMPLER_NAMES)))
    return value


def normalize_scheduler(name: Optional[str]) -> str:
    value = (name or "").strip()
    if value in ("", "跟随一采"):
        return DEFAULT_SCHEDULER
    if value not in SCHEDULER_NAMES:
        raise ValueError(
            "unsupported scheduler {!r}; expected one of {}".format(name, ", ".join(SCHEDULER_NAMES)))
    return value


def time_snr_shift(alpha, t):
    if alpha == 1.0:
        return t
    return alpha * t / (1 + (alpha - 1) * t)


def time_shift_sigma(sigma: float, from_shift: float, to_shift: float) -> float:
    base = sigma / (from_shift + sigma * (1.0 - from_shift))
    return to_shift * base / (1.0 + (to_shift - 1.0) * base)


def sigma_table(shift: float, timesteps: int = 1000, multiplier: int = 1000) -> torch.Tensor:
    """``ModelSamplingDiscreteFlow.sigmas`` in ComfyUI's fp32 tensor arithmetic.

    Doing the same numbers through Python floats shifts the last bit for many
    step counts (steps 3/5/6/7/9-12 at shift 12 differ from
    ``comfy.samplers.calculate_sigmas`` by one float32 ulp), which is enough to
    stop a bit-exact match at exactly those step counts.
    """
    return _sigma_table_t(shift, timesteps, multiplier)


def _sigma_table_t(shift: float, timesteps: int = 1000, multiplier: int = 1000) -> torch.Tensor:
    ts = torch.arange(1, timesteps + 1, dtype=torch.float32) / timesteps * multiplier
    return time_snr_shift(shift, ts / multiplier)


def simple_scheduler(steps: int, shift: float) -> torch.Tensor:
    table = sigma_table(shift)
    ss = len(table) / steps
    sigs = [float(table[-(1 + int(x * ss))]) for x in range(steps)]
    sigs.append(0.0)
    return torch.FloatTensor(sigs)


def _append_zero(x: torch.Tensor) -> torch.Tensor:
    return torch.cat([x, x.new_zeros([1])])


# ---------------------------------------------------------------------------
# schedulers (comfy/samplers.py + comfy/k_diffusion/sampling.py)
# ---------------------------------------------------------------------------


def _normal_scheduler(table: torch.Tensor, shift: float, steps: int, sgm: bool) -> torch.Tensor:
    start = float(table[-1]) * 1000.0
    end = float(table[0]) * 1000.0
    append_zero = True
    if sgm:
        timesteps = torch.linspace(start, end, steps + 1)[:-1]
    else:
        if math.isclose(float(time_snr_shift(shift, end / 1000.0)), 0.0, abs_tol=0.00001):
            steps += 1
            append_zero = False
        timesteps = torch.linspace(start, end, steps)
    sigs = time_snr_shift(shift, timesteps / 1000.0)
    if append_zero:
        sigs = _append_zero(sigs)
    return sigs


def _ddim_scheduler(table: torch.Tensor, steps: int) -> torch.Tensor:
    x = 1
    if math.isclose(float(table[x]), 0, abs_tol=0.00001):
        steps += 1
        sigs: list[float] = []
    else:
        sigs = [0.0]
    ss = max(len(table) // steps, 1)
    while x < len(table):
        sigs.append(float(table[x]))
        x += ss
    sigs = sigs[::-1]
    return torch.FloatTensor(sigs)


def _beta_scheduler(table: torch.Tensor, steps: int) -> torch.Tensor:
    import numpy as np
    from scipy import stats

    total_timesteps = len(table) - 1
    ts = 1 - np.linspace(0, 1, steps, endpoint=False)
    ts = np.rint(stats.beta.ppf(ts, 0.6, 0.6) * total_timesteps)
    sigs: list[float] = []
    last_t = -1
    for t in ts:
        if t != last_t:
            sigs.append(float(table[int(t)]))
        last_t = t
    sigs.append(0.0)
    return torch.FloatTensor(sigs)


def _linear_quadratic_scheduler(steps: int, sigma_max: float,
                                threshold_noise: float = 0.025) -> torch.Tensor:
    if steps == 1:
        sigma_schedule = [1.0, 0.0]
    else:
        linear_steps = steps // 2
        linear = [i * threshold_noise / linear_steps for i in range(linear_steps)]
        diff = linear_steps - threshold_noise * steps
        quadratic_steps = steps - linear_steps
        quadratic_coef = diff / (linear_steps * quadratic_steps ** 2)
        linear_coef = threshold_noise / linear_steps - 2 * diff / (quadratic_steps ** 2)
        const = quadratic_coef * (linear_steps ** 2)
        quadratic = [
            quadratic_coef * (i ** 2) + linear_coef * i + const
            for i in range(linear_steps, steps)
        ]
        sigma_schedule = [1.0 - x for x in linear + quadratic + [1.0]]
    return torch.FloatTensor(sigma_schedule) * sigma_max


def _karras_scheduler(n: int, sigma_min: float, sigma_max: float, rho: float = 7.0) -> torch.Tensor:
    ramp = torch.linspace(0, 1, n)
    min_inv_rho = sigma_min ** (1 / rho)
    max_inv_rho = sigma_max ** (1 / rho)
    sigmas = (max_inv_rho + ramp * (min_inv_rho - max_inv_rho)) ** rho
    return _append_zero(sigmas)


def _exponential_scheduler(n: int, sigma_min: float, sigma_max: float) -> torch.Tensor:
    sigmas = torch.linspace(math.log(sigma_max), math.log(sigma_min), n).exp()
    return _append_zero(sigmas)


def _kl_optimal_scheduler(n: int, sigma_min: float, sigma_max: float) -> torch.Tensor:
    adj_idxs = torch.arange(n, dtype=torch.float).div_(n - 1)
    sigmas = adj_idxs.new_zeros(n + 1)
    sigmas[:-1] = (adj_idxs * math.atan(sigma_min) + (1 - adj_idxs) * math.atan(sigma_max)).tan_()
    return sigmas


def _scheduler_sigmas(scheduler: str, steps: int, shift: float) -> torch.Tensor:
    table = _sigma_table_t(shift)
    sigma_min = float(table[0])
    sigma_max = float(table[-1])
    if scheduler == "simple":
        return simple_scheduler(steps, shift)
    if scheduler == "normal":
        return _normal_scheduler(table, shift, steps, sgm=False)
    if scheduler == "sgm_uniform":
        return _normal_scheduler(table, shift, steps, sgm=True)
    if scheduler == "ddim_uniform":
        return _ddim_scheduler(table, steps)
    if scheduler == "beta":
        return _beta_scheduler(table, steps)
    if scheduler == "linear_quadratic":
        return _linear_quadratic_scheduler(steps, sigma_max)
    if scheduler == "karras":
        return _karras_scheduler(steps, sigma_min, sigma_max)
    if scheduler == "exponential":
        return _exponential_scheduler(steps, sigma_min, sigma_max)
    if scheduler == "kl_optimal":
        return _kl_optimal_scheduler(steps, sigma_min, sigma_max)
    raise ValueError("unsupported scheduler {!r}".format(scheduler))


def build_sigmas(scheduler: str, steps: int, shift: float,
                 sampler: Optional[str] = None) -> torch.Tensor:
    """ComfyUI's ``KSampler.set_steps`` schedule for ``sampler`` + ``scheduler``."""
    scheduler = normalize_scheduler(scheduler)
    steps = max(1, int(steps))
    discard = sampler in DISCARD_PENULTIMATE
    if discard:
        steps += 1
    sigmas = _scheduler_sigmas(scheduler, steps, shift)
    if discard:
        sigmas = torch.cat([sigmas[:-2], sigmas[-1:]])
    return sigmas


def fewstep_sigmas(steps: int, shift: float) -> tuple[float, ...]:
    """The H3-Tiny few-step grid: ``shift(linspace(1, 0, steps + 1))``.

    The students were distilled on this grid (shift 12 in the reference) and
    embed each step's endpoint ``r`` next to ``t``; KSampler's ``simple``
    schedule samples the 1000-point table instead and lands one ulp off it.
    """
    grid = torch.linspace(1.0, 0.0, max(1, int(steps)) + 1, dtype=torch.float64)
    shifted = (shift * grid / (1.0 + (shift - 1.0) * grid)).to(torch.float32)
    return tuple(float(value) for value in shifted)


def audio_scale(shift_video: float, shift_audio: Optional[float]) -> float:
    if shift_audio is None:
        return 1.0
    return shift_video / shift_audio


def prepare_noise(
    seed: int,
    video_shape: Sequence[int],
    audio_shape: Sequence[int],
    video_dtype: torch.dtype = torch.float32,
    audio_dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One generator for both streams, video first: ComfyUI's nested prepare_noise."""
    # A private generator, not ``torch.manual_seed``: that seeds the *process*
    # CPU generator, and the series draws pass-1/pass-2 noise for several
    # segments on parallel replica threads.  Measured with four threads on this
    # seed: two distinct noise tensors came back, i.e. a segment silently
    # sampled against another segment's draw.  The stream is unchanged (a
    # Generator seeded with ``seed`` produces exactly what ``manual_seed`` did).
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    video = torch.randn(tuple(video_shape), dtype=torch.float32, generator=generator, device="cpu").to(video_dtype)
    audio = torch.randn(tuple(audio_shape), dtype=torch.float32, generator=generator, device="cpu").to(audio_dtype)
    return video, audio


def initial_latents(
    video_latent: torch.Tensor,
    audio_latent: torch.Tensor,
    video_noise: torch.Tensor,
    audio_noise: torch.Tensor,
    sigma0: float,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``CONST.noise_scaling`` on both streams; the audio side is pre-scaled."""
    video = sigma0 * video_noise + (1.0 - sigma0) * video_latent
    audio = sigma0 * audio_noise + (1.0 - sigma0) * (audio_latent * scale)
    return video, audio


# ---------------------------------------------------------------------------
# noise samplers (comfy/k_diffusion/sampling.py)
# ---------------------------------------------------------------------------


def default_noise_sampler(x: torch.Tensor, seed: Optional[int] = None):
    if seed is not None:
        if x.device == torch.device("cpu"):
            seed += 1
        generator = torch.Generator(device=x.device)
        generator.manual_seed(seed)
    else:
        generator = None

    def sample(sigma, sigma_next):
        return torch.randn(x.size(), dtype=x.dtype, layout=x.layout, device=x.device, generator=generator)

    return sample


class _BatchedBrownianTree:
    """Wrapper around ``torchsde.BrownianTree`` with batch entropy."""

    def __init__(self, x, t0, t1, seed=None, **kwargs):
        import torchsde

        self.cpu_tree = kwargs.pop("cpu", True)
        t0, t1, self.sign = self.sort(t0, t1)
        w0 = kwargs.pop("w0", None)
        if w0 is None:
            w0 = torch.zeros_like(x)
        self.batched = False
        if seed is None:
            seed = (torch.randint(0, 2 ** 63 - 1, ()).item(),)
        elif isinstance(seed, (tuple, list)):
            if len(seed) != x.shape[0]:
                raise ValueError("A seed list must match the batch size.")
            self.batched = True
            w0 = w0[0]
        else:
            seed = (seed,)
        if self.cpu_tree:
            t0, w0, t1 = t0.detach().cpu(), w0.detach().cpu(), t1.detach().cpu()
        self.trees = tuple(torchsde.BrownianTree(t0, w0, t1, entropy=s, **kwargs) for s in seed)

    @staticmethod
    def sort(a, b):
        return (a, b, 1) if a < b else (b, a, -1)

    def __call__(self, t0, t1):
        t0, t1, sign = self.sort(t0, t1)
        device, dtype = t0.device, t0.dtype
        if self.cpu_tree:
            t0, t1 = t0.detach().cpu().float(), t1.detach().cpu().float()
        w = torch.stack([tree(t0, t1) for tree in self.trees]).to(device=device, dtype=dtype) * (self.sign * sign)
        return w if self.batched else w[0]


class BrownianTreeNoiseSampler:
    def __init__(self, x, sigma_min, sigma_max, seed=None, transform=lambda t: t, cpu=False):
        self.transform = transform
        t0, t1 = self.transform(torch.as_tensor(sigma_min)), self.transform(torch.as_tensor(sigma_max))
        self.tree = _BatchedBrownianTree(x, t0, t1, seed, cpu=cpu)

    def __call__(self, sigma, sigma_next):
        t0, t1 = self.transform(torch.as_tensor(sigma)), self.transform(torch.as_tensor(sigma_next))
        return self.tree(t0, t1) / (t1 - t0).abs().sqrt()


# ---------------------------------------------------------------------------
# sampler arithmetic
# ---------------------------------------------------------------------------


def _to_d(x, sigma, denoised):
    return (x - denoised) / sigma


def _ancestral_step(sigma_from, sigma_to, eta=1.0):
    if not eta:
        return sigma_to, 0.0
    sigma_up = min(sigma_to, eta * (sigma_to ** 2 * (sigma_from ** 2 - sigma_to ** 2) / sigma_from ** 2) ** 0.5)
    sigma_down = (sigma_to ** 2 - sigma_up ** 2) ** 0.5
    return sigma_down, sigma_up


def _half_log_snr(sigma):
    return sigma.logit().neg()


def _sigma_from_half_log_snr(value):
    return value.neg().sigmoid()


def _offset_first_sigma(sigmas: torch.Tensor, shift: float) -> torch.Tensor:
    if len(sigmas) <= 1:
        return sigmas
    if sigmas[0] >= 1:
        sigmas = sigmas.clone()
        sigmas[0] = time_snr_shift(shift, 1.0 - 1e-4)
    return sigmas


def _report(callback, x, i, sigma, denoised):
    if callback is not None:
        callback({"x": x, "i": i, "sigma": sigma, "sigma_hat": sigma, "denoised": denoised})


# ---------------------------------------------------------------------------
# reference sampler ports
# ---------------------------------------------------------------------------


def _sample_euler(model, x, sigmas, *, seed, callback, shift, noise_scale=1.0):
    for i in range(len(sigmas) - 1):
        sigma = sigmas[i]
        denoised = model(x, sigma, step=i)
        _report(callback, x, i, sigma, denoised)
        d = _to_d(x, sigma, denoised)
        x = x + d * (sigmas[i + 1] - sigma)
    return x


def _sample_euler_ancestral(model, x, sigmas, *, seed, callback, shift, noise_scale=1.0):
    # CONST models are dispatched to sample_euler_ancestral_RF.
    noise_sampler = default_noise_sampler(x, seed=seed)
    s_noise = 1.0 * noise_scale
    eta = 1.0
    for i in range(len(sigmas) - 1):
        sigma = sigmas[i]
        denoised = model(x, sigma, step=i)
        _report(callback, x, i, sigma, denoised)
        if sigmas[i + 1] == 0:
            x = denoised
        else:
            downstep_ratio = 1 + (sigmas[i + 1] / sigma - 1) * eta
            sigma_down = sigmas[i + 1] * downstep_ratio
            alpha_ip1 = 1 - sigmas[i + 1]
            alpha_down = 1 - sigma_down
            renoise_coeff = (sigmas[i + 1] ** 2 - sigma_down ** 2 * alpha_ip1 ** 2 / alpha_down ** 2) ** 0.5
            sigma_down_i_ratio = sigma_down / sigma
            x = sigma_down_i_ratio * x + (1 - sigma_down_i_ratio) * denoised
            if eta > 0:
                x = (alpha_ip1 / alpha_down) * x + noise_sampler(sigma, sigmas[i + 1]) * s_noise * renoise_coeff
    return x


def _sample_heun(model, x, sigmas, *, seed, callback, shift, noise_scale=1.0):
    for i in range(len(sigmas) - 1):
        sigma = sigmas[i]
        denoised = model(x, sigma, step=i)
        _report(callback, x, i, sigma, denoised)
        d = _to_d(x, sigma, denoised)
        dt = sigmas[i + 1] - sigma
        if sigmas[i + 1] == 0:
            x = x + d * dt
        else:
            x_2 = x + d * dt
            denoised_2 = model(x_2, sigmas[i + 1], step=i)
            d_2 = _to_d(x_2, sigmas[i + 1], denoised_2)
            x = x + (d + d_2) / 2 * dt
    return x


def _sample_dpmpp_2m(model, x, sigmas, *, seed, callback, shift, noise_scale=1.0):
    sigma_fn = lambda t: t.neg().exp()
    t_fn = lambda sigma: sigma.log().neg()
    old_denoised = None
    for i in range(len(sigmas) - 1):
        sigma = sigmas[i]
        denoised = model(x, sigma, step=i)
        _report(callback, x, i, sigma, denoised)
        t, t_next = t_fn(sigma), t_fn(sigmas[i + 1])
        h = t_next - t
        if old_denoised is None or sigmas[i + 1] == 0:
            x = (sigma_fn(t_next) / sigma_fn(t)) * x - (-h).expm1() * denoised
        else:
            h_last = t - t_fn(sigmas[i - 1])
            r = h_last / h
            denoised_d = (1 + 1 / (2 * r)) * denoised - (1 / (2 * r)) * old_denoised
            x = (sigma_fn(t_next) / sigma_fn(t)) * x - (-h).expm1() * denoised_d
        old_denoised = denoised
    return x


def _sample_dpmpp_sde(model, x, sigmas, *, seed, callback, shift, noise_scale=1.0, r=1 / 2):
    if len(sigmas) <= 1:
        return x
    positive = sigmas[sigmas > 0]
    sigma_min, sigma_max = positive.min(), sigmas.max()
    noise_sampler = BrownianTreeNoiseSampler(x, sigma_min, sigma_max, seed=seed, cpu=True)
    sigmas = _offset_first_sigma(sigmas, shift)
    s_noise = 1.0 * noise_scale
    eta = 1.0
    for i in range(len(sigmas) - 1):
        sigma = sigmas[i]
        denoised = model(x, sigma, step=i)
        _report(callback, x, i, sigma, denoised)
        if sigmas[i + 1] == 0:
            x = denoised
        else:
            lambda_s, lambda_t = _half_log_snr(sigma), _half_log_snr(sigmas[i + 1])
            h = lambda_t - lambda_s
            lambda_s_1 = lambda_s + r * h
            fac = 1 / (2 * r)
            sigma_s_1 = _sigma_from_half_log_snr(lambda_s_1)
            alpha_s = sigma * lambda_s.exp()
            alpha_s_1 = sigma_s_1 * lambda_s_1.exp()
            alpha_t = sigmas[i + 1] * lambda_t.exp()

            sd, su = _ancestral_step(lambda_s.neg().exp(), lambda_s_1.neg().exp(), eta)
            lambda_s_1_ = sd.log().neg()
            h_ = lambda_s_1_ - lambda_s
            x_2 = (alpha_s_1 / alpha_s) * (-h_).exp() * x - alpha_s_1 * (-h_).expm1() * denoised
            if eta > 0 and s_noise > 0:
                x_2 = x_2 + alpha_s_1 * noise_sampler(sigma, sigma_s_1) * s_noise * su
            denoised_2 = model(x_2, sigma_s_1, step=i)

            sd, su = _ancestral_step(lambda_s.neg().exp(), lambda_t.neg().exp(), eta)
            lambda_t_ = sd.log().neg()
            h_ = lambda_t_ - lambda_s
            denoised_d = (1 - fac) * denoised + fac * denoised_2
            x = (alpha_t / alpha_s) * (-h_).exp() * x - alpha_t * (-h_).expm1() * denoised_d
            if eta > 0 and s_noise > 0:
                x = x + alpha_t * noise_sampler(sigma, sigmas[i + 1]) * s_noise * su
    return x


def _sample_dpmpp_2m_sde(model, x, sigmas, *, seed, callback, shift, noise_scale=1.0,
                         solver_type="midpoint"):
    if len(sigmas) <= 1:
        return x
    if solver_type not in {"heun", "midpoint"}:
        raise ValueError("solver_type must be 'heun' or 'midpoint'")
    positive = sigmas[sigmas > 0]
    sigma_min, sigma_max = positive.min(), sigmas.max()
    noise_sampler = BrownianTreeNoiseSampler(x, sigma_min, sigma_max, seed=seed, cpu=True)
    sigmas = _offset_first_sigma(sigmas, shift)
    s_noise = 1.0 * noise_scale
    eta = 1.0
    old_denoised = None
    h, h_last = None, None
    for i in range(len(sigmas) - 1):
        sigma = sigmas[i]
        denoised = model(x, sigma, step=i)
        _report(callback, x, i, sigma, denoised)
        if sigmas[i + 1] == 0:
            x = denoised
        else:
            lambda_s, lambda_t = _half_log_snr(sigma), _half_log_snr(sigmas[i + 1])
            h = lambda_t - lambda_s
            h_eta = h * (eta + 1)
            alpha_t = sigmas[i + 1] * lambda_t.exp()
            x = sigmas[i + 1] / sigma * (-h * eta).exp() * x + alpha_t * (-h_eta).expm1().neg() * denoised
            if old_denoised is not None:
                r = h_last / h
                if solver_type == "heun":
                    x = x + alpha_t * ((-h_eta).expm1().neg() / (-h_eta) + 1) * (1 / r) * (denoised - old_denoised)
                else:
                    x = x + 0.5 * alpha_t * (-h_eta).expm1().neg() * (1 / r) * (denoised - old_denoised)
            if eta > 0 and s_noise > 0:
                x = x + noise_sampler(sigma, sigmas[i + 1]) * sigmas[i + 1] * (-2 * h * eta).expm1().neg().sqrt() * s_noise
        old_denoised = denoised
        h_last = h
    return x


def _sample_dpmpp_3m_sde(model, x, sigmas, *, seed, callback, shift, noise_scale=1.0):
    if len(sigmas) <= 1:
        return x
    positive = sigmas[sigmas > 0]
    sigma_min, sigma_max = positive.min(), sigmas.max()
    noise_sampler = BrownianTreeNoiseSampler(x, sigma_min, sigma_max, seed=seed, cpu=True)
    sigmas = _offset_first_sigma(sigmas, shift)
    s_noise = 1.0 * noise_scale
    eta = 1.0
    denoised_1, denoised_2 = None, None
    h, h_1, h_2 = None, None, None
    for i in range(len(sigmas) - 1):
        sigma = sigmas[i]
        denoised = model(x, sigma, step=i)
        _report(callback, x, i, sigma, denoised)
        if sigmas[i + 1] == 0:
            x = denoised
        else:
            lambda_s, lambda_t = _half_log_snr(sigma), _half_log_snr(sigmas[i + 1])
            h = lambda_t - lambda_s
            h_eta = h * (eta + 1)
            alpha_t = sigmas[i + 1] * lambda_t.exp()
            x = sigmas[i + 1] / sigma * (-h * eta).exp() * x + alpha_t * (-h_eta).expm1().neg() * denoised
            if h_2 is not None:
                r0 = h_1 / h
                r1 = h_2 / h
                d1_0 = (denoised - denoised_1) / r0
                d1_1 = (denoised_1 - denoised_2) / r1
                d1 = d1_0 + (d1_0 - d1_1) * r0 / (r0 + r1)
                d2 = (d1_0 - d1_1) / (r0 + r1)
                phi_2 = h_eta.neg().expm1() / h_eta + 1
                phi_3 = phi_2 / h_eta - 0.5
                x = x + (alpha_t * phi_2) * d1 - (alpha_t * phi_3) * d2
            elif h_1 is not None:
                r = h_1 / h
                d = (denoised - denoised_1) / r
                phi_2 = h_eta.neg().expm1() / h_eta + 1
                x = x + (alpha_t * phi_2) * d
            if eta > 0 and s_noise > 0:
                x = x + noise_sampler(sigma, sigmas[i + 1]) * sigmas[i + 1] * (-2 * h * eta).expm1().neg().sqrt() * s_noise
        denoised_1, denoised_2 = denoised, denoised_1
        h_1, h_2 = h, h_1
    return x


def _linear_multistep_coeff(order: int, t, i: int, j: int) -> float:
    from scipy import integrate

    if order - 1 > i:
        raise ValueError("Order {} too high for step {}".format(order, i))

    def fn(tau):
        prod = 1.0
        for k in range(order):
            if j == k:
                continue
            prod *= (tau - t[i - k]) / (t[i - j] - t[i - k])
        return prod

    return integrate.quad(fn, t[i], t[i + 1], epsrel=1e-4)[0]


def _sample_lms(model, x, sigmas, *, seed, callback, shift, noise_scale=1.0, order=4):
    sigmas_cpu = sigmas.detach().cpu().numpy()
    ds = []
    for i in range(len(sigmas) - 1):
        sigma = sigmas[i]
        denoised = model(x, sigma, step=i)
        d = _to_d(x, sigma, denoised)
        ds.append(d)
        if len(ds) > order:
            ds.pop(0)
        _report(callback, x, i, sigma, denoised)
        if sigmas[i + 1] == 0:
            x = denoised
        else:
            cur_order = min(i + 1, order)
            coeffs = [_linear_multistep_coeff(cur_order, sigmas_cpu, i, j) for j in range(cur_order)]
            x = x + sum(coeff * d for coeff, d in zip(coeffs, reversed(ds)))
    return x


def _ddpm_step(x, sigma, sigma_prev, noise, noise_sampler):
    alpha_cumprod = 1 / ((sigma * sigma) + 1)
    alpha_cumprod_prev = 1 / ((sigma_prev * sigma_prev) + 1)
    alpha = alpha_cumprod / alpha_cumprod_prev
    mu = (1.0 / alpha).sqrt() * (x - (1 - alpha) * noise / (1 - alpha_cumprod).sqrt())
    if sigma_prev > 0:
        mu = mu + ((1 - alpha) * (1.0 - alpha_cumprod_prev) / (1.0 - alpha_cumprod)).sqrt() * noise_sampler(sigma, sigma_prev)
    return mu


def _sample_ddpm(model, x, sigmas, *, seed, callback, shift, noise_scale=1.0):
    noise_sampler = default_noise_sampler(x, seed=seed)
    for i in range(len(sigmas) - 1):
        sigma = sigmas[i]
        denoised = model(x, sigma, step=i)
        _report(callback, x, i, sigma, denoised)
        x = _ddpm_step(x / torch.sqrt(1.0 + sigma ** 2.0), sigma, sigmas[i + 1],
                       (x - denoised) / sigma, noise_sampler)
        if sigmas[i + 1] != 0:
            x = x * torch.sqrt(1.0 + sigmas[i + 1] ** 2.0)
    return x


def _sample_lcm(model, x, sigmas, *, seed, callback, shift, noise_scale=1.0):
    noise_sampler = default_noise_sampler(x, seed=seed)
    n_steps = max(1, len(sigmas) - 1)
    for i in range(n_steps):
        sigma = sigmas[i]
        denoised = model(x, sigma, step=i)
        _report(callback, x, i, sigma, denoised)
        x = denoised
        if sigmas[i + 1] > 0:
            noise = noise_sampler(sigma, sigmas[i + 1])
            x = sigmas[i + 1] * (noise_scale * noise) + (1.0 - sigmas[i + 1]) * x
    return x


def _sample_res_multistep(model, x, sigmas, *, seed, callback, shift, noise_scale=1.0):
    noise_sampler = default_noise_sampler(x, seed=seed)
    sigma_fn = lambda t: t.neg().exp()
    t_fn = lambda sigma: sigma.log().neg()
    phi1_fn = lambda t: torch.expm1(t) / t
    phi2_fn = lambda t: (phi1_fn(t) - 1.0) / t
    old_sigma_down = None
    old_denoised = None
    for i in range(len(sigmas) - 1):
        sigma = sigmas[i]
        denoised = model(x, sigma, step=i)
        _report(callback, x, i, sigma, denoised)
        sigma_down, sigma_up = _ancestral_step(sigma, sigmas[i + 1], eta=0.0)
        if sigma_down == 0 or old_denoised is None:
            d = _to_d(x, sigma, denoised)
            x = x + d * (sigma_down - sigma)
        else:
            t, t_old, t_next, t_prev = t_fn(sigma), t_fn(old_sigma_down), t_fn(sigma_down), t_fn(sigmas[i - 1])
            h = t_next - t
            c2 = (t_prev - t_old) / h
            phi1_val, phi2_val = phi1_fn(-h), phi2_fn(-h)
            b1 = torch.nan_to_num(phi1_val - phi2_val / c2, nan=0.0)
            b2 = torch.nan_to_num(phi2_val / c2, nan=0.0)
            x = sigma_fn(h) * x + h * (b1 * denoised + b2 * old_denoised)
        if sigma_up > 0:
            x = x + noise_sampler(sigma, sigmas[i + 1]) * noise_scale * sigma_up
        old_denoised = denoised
        old_sigma_down = sigma_down
    return x


# ---------------------------------------------------------------------------
# UniPC (comfy/extra_samplers/uni_pc.py)
# ---------------------------------------------------------------------------


def _expand_dims(v, dims):
    return v[(...,) + (None,) * (dims - 1)]


class _SigmaConvert:
    schedule = ""

    def marginal_log_mean_coeff(self, sigma):
        return 0.5 * torch.log(1 / ((sigma * sigma) + 1))

    def marginal_alpha(self, t):
        return torch.exp(self.marginal_log_mean_coeff(t))

    def marginal_std(self, t):
        return torch.sqrt(1.0 - torch.exp(2.0 * self.marginal_log_mean_coeff(t)))

    def marginal_lambda(self, t):
        log_mean_coeff = self.marginal_log_mean_coeff(t)
        log_std = 0.5 * torch.log(1.0 - torch.exp(2.0 * log_mean_coeff))
        return log_mean_coeff - log_std


class _UniPC:
    def __init__(self, model_fn, noise_schedule, predict_x0=True, thresholding=False,
                 max_val=1.0, variant="bh1"):
        self.model = model_fn
        self.noise_schedule = noise_schedule
        self.variant = variant
        self.predict_x0 = predict_x0
        self.thresholding = thresholding
        self.max_val = max_val
        self.step_index = 0

    def noise_prediction_fn(self, x, t):
        return self.model(x, t, step=self.step_index)

    def data_prediction_fn(self, x, t):
        noise = self.noise_prediction_fn(x, t)
        dims = x.dim()
        alpha_t, sigma_t = self.noise_schedule.marginal_alpha(t), self.noise_schedule.marginal_std(t)
        x0 = (x - _expand_dims(sigma_t, dims) * noise) / _expand_dims(alpha_t, dims)
        if self.thresholding:
            p = 0.995
            s = torch.quantile(torch.abs(x0).reshape((x0.shape[0], -1)), p, dim=1)
            s = _expand_dims(torch.maximum(s, self.max_val * torch.ones_like(s).to(s.device)), dims)
            x0 = torch.clamp(x0, -s, s) / s
        return x0

    def model_fn(self, x, t):
        if self.predict_x0:
            return self.data_prediction_fn(x, t)
        return self.noise_prediction_fn(x, t)

    def multistep_uni_pc_bh_update(self, x, model_prev_list, t_prev_list, t, order, x_t=None,
                                   use_corrector=True):
        ns = self.noise_schedule
        assert order <= len(model_prev_list)
        dims = x.dim()

        t_prev_0 = t_prev_list[-1]
        lambda_prev_0 = ns.marginal_lambda(t_prev_0)
        lambda_t = ns.marginal_lambda(t)
        model_prev_0 = model_prev_list[-1]
        sigma_prev_0, sigma_t = ns.marginal_std(t_prev_0), ns.marginal_std(t)
        log_alpha_prev_0, log_alpha_t = ns.marginal_log_mean_coeff(t_prev_0), ns.marginal_log_mean_coeff(t)
        alpha_t = torch.exp(log_alpha_t)

        h = lambda_t - lambda_prev_0

        rks = []
        D1s = []
        for i in range(1, order):
            t_prev_i = t_prev_list[-(i + 1)]
            model_prev_i = model_prev_list[-(i + 1)]
            lambda_prev_i = ns.marginal_lambda(t_prev_i)
            rk = ((lambda_prev_i - lambda_prev_0) / h)[0]
            rks.append(rk)
            D1s.append((model_prev_i - model_prev_0) / rk)

        rks.append(1.0)
        rks = torch.tensor(rks, device=x.device)

        R = []
        b = []

        hh = -h[0] if self.predict_x0 else h[0]
        h_phi_1 = torch.expm1(hh)
        h_phi_k = h_phi_1 / hh - 1

        factorial_i = 1
        if self.variant == "bh1":
            B_h = hh
        elif self.variant == "bh2":
            B_h = torch.expm1(hh)
        else:
            raise NotImplementedError()

        for i in range(1, order + 1):
            R.append(torch.pow(rks, i - 1))
            b.append(h_phi_k * factorial_i / B_h)
            factorial_i *= (i + 1)
            h_phi_k = h_phi_k / hh - 1 / factorial_i

        R = torch.stack(R)
        b = torch.tensor(b, device=x.device)

        use_predictor = len(D1s) > 0 and x_t is None
        if len(D1s) > 0:
            D1s = torch.stack(D1s, dim=1)
            if x_t is None:
                if order == 2:
                    rhos_p = torch.tensor([0.5], device=b.device)
                else:
                    rhos_p = torch.linalg.solve(R[:-1, :-1], b[:-1])
        else:
            D1s = None

        if use_corrector:
            if order == 1:
                rhos_c = torch.tensor([0.5], device=b.device)
            else:
                rhos_c = torch.linalg.solve(R, b)

        model_t = None
        if self.predict_x0:
            x_t_ = _expand_dims(sigma_t / sigma_prev_0, dims) * x - _expand_dims(alpha_t * h_phi_1, dims) * model_prev_0
            if x_t is None:
                if use_predictor:
                    pred_res = torch.tensordot(D1s, rhos_p, dims=([1], [0]))
                else:
                    pred_res = 0
                x_t = x_t_ - _expand_dims(alpha_t * B_h, dims) * pred_res
            if use_corrector:
                model_t = self.model_fn(x_t, t)
                if D1s is not None:
                    corr_res = torch.tensordot(D1s, rhos_c[:-1], dims=([1], [0]))
                else:
                    corr_res = 0
                D1_t = model_t - model_prev_0
                x_t = x_t_ - _expand_dims(alpha_t * B_h, dims) * (corr_res + rhos_c[-1] * D1_t)
        else:
            x_t_ = _expand_dims(torch.exp(log_alpha_t - log_alpha_prev_0), dims) * x - _expand_dims(sigma_t * h_phi_1, dims) * model_prev_0
            if x_t is None:
                if use_predictor:
                    pred_res = torch.einsum("k,bkchw->bchw", rhos_p, D1s)
                else:
                    pred_res = 0
                x_t = x_t_ - _expand_dims(sigma_t * B_h, dims) * pred_res
            if use_corrector:
                model_t = self.model_fn(x_t, t)
                if D1s is not None:
                    corr_res = torch.einsum("k,bkchw->bchw", rhos_c[:-1], D1s)
                else:
                    corr_res = 0
                D1_t = model_t - model_prev_0
                x_t = x_t_ - _expand_dims(sigma_t * B_h, dims) * (corr_res + rhos_c[-1] * D1_t)
        return x_t, model_t

    def sample(self, x, timesteps, order=3, lower_order_final=True, callback=None):
        steps = len(timesteps) - 1
        assert steps >= order
        model_prev_list = None
        t_prev_list = None
        for step_index in range(steps):
            self.step_index = step_index
            if step_index == 0:
                model_prev_list = [self.model_fn(x, timesteps[0])]
                t_prev_list = [timesteps[0]]
            elif step_index < order:
                init_order = step_index
                vec_t = timesteps[init_order].expand(x.shape[0])
                x, model_x = self.multistep_uni_pc_bh_update(
                    x, model_prev_list, t_prev_list, vec_t, init_order, use_corrector=True)
                if model_x is None:
                    model_x = self.model_fn(x, vec_t)
                model_prev_list.append(model_x)
                t_prev_list.append(vec_t)
            else:
                extra_final_step = 1 if step_index == (steps - 1) else 0
                for step in range(step_index, step_index + 1 + extra_final_step):
                    vec_t = timesteps[step].expand(x.shape[0])
                    step_order = min(order, steps + 1 - step) if lower_order_final else order
                    use_corrector = step != steps
                    x, model_x = self.multistep_uni_pc_bh_update(
                        x, model_prev_list, t_prev_list, vec_t, step_order, use_corrector=use_corrector)
                    for i in range(order - 1):
                        t_prev_list[i] = t_prev_list[i + 1]
                        model_prev_list[i] = model_prev_list[i + 1]
                    t_prev_list[-1] = vec_t
                    if step < steps:
                        if model_x is None:
                            model_x = self.model_fn(x, vec_t)
                        model_prev_list[-1] = model_x
            if callback is not None:
                callback({"x": x, "i": step_index, "denoised": model_prev_list[-1]})
        return x


def _predict_eps_sigma(model, x_in, sigma_in, step):
    sigma = sigma_in.view(sigma_in.shape[:1] + (1,) * (x_in.ndim - 1))
    scaled = x_in * ((sigma ** 2 + 1.0) ** 0.5)
    return (scaled - model(scaled, sigma_in, step=step)) / sigma


def _sample_uni_pc(model, x, sigmas, *, seed, callback, shift, noise_scale=1.0, variant="bh1"):
    timesteps = sigmas.clone()
    if sigmas[-1] == 0:
        timesteps[-1] = 0.001
    ns = _SigmaConvert()
    x = x / torch.sqrt(1.0 + timesteps[0] ** 2.0)

    def eps_fn(x_in, t, step=None):
        return _predict_eps_sigma(model, x_in, t, step)

    solver = _UniPC(eps_fn, ns, predict_x0=True, thresholding=False, variant=variant)
    order = min(3, len(timesteps) - 2)
    x = solver.sample(x, timesteps=timesteps, order=order, lower_order_final=True, callback=callback)
    x = x / ns.marginal_alpha(timesteps[-1])
    return x


_SAMPLE_FUNCTIONS: dict[str, Callable[..., torch.Tensor]] = {
    "res_multistep": _sample_res_multistep,
    "uni_pc": _sample_uni_pc,
    "uni_pc_bh2": lambda model, x, sigmas, **kwargs: _sample_uni_pc(model, x, sigmas, variant="bh2", **kwargs),
    "euler": _sample_euler,
    "euler_ancestral": _sample_euler_ancestral,
    "heun": _sample_heun,
    "dpmpp_2m": _sample_dpmpp_2m,
    "dpmpp_2m_sde": _sample_dpmpp_2m_sde,
    "dpmpp_3m_sde": _sample_dpmpp_3m_sde,
    "dpmpp_sde": _sample_dpmpp_sde,
    "lcm": _sample_lcm,
    "ddpm": _sample_ddpm,
    "lms": _sample_lms,
}


def _pack(video: torch.Tensor, audio: torch.Tensor, nv: int) -> torch.Tensor:
    return torch.cat([video.reshape(video.shape[0], 1, -1),
                      audio.reshape(audio.shape[0], 1, -1)], dim=-1)


def _unpack(x: torch.Tensor, video_shape, audio_shape, nv: int):
    video = x[..., :nv].reshape(video_shape)
    audio = x[..., nv:].reshape(audio_shape)
    return video, audio


def _numel(shape: Sequence[int]) -> int:
    total = 1
    for size in shape[1:]:
        total *= int(size)
    return total


def sample_av(
    model_fn: Callable[..., tuple[torch.Tensor, torch.Tensor]],
    video: torch.Tensor,
    audio: torch.Tensor,
    context: torch.Tensor,
    payload: dict[str, Any],
    *,
    steps: int = 0,
    shift_video: float,
    shift_audio: Optional[float],
    sampler: str = DEFAULT_SAMPLER,
    scheduler: str = DEFAULT_SCHEDULER,
    sigmas: Sequence[float] | None = None,
    guidance: float = 1.0,
    attention_backend: str = "",
    seed: Optional[int] = None,
    on_step: Optional[Callable[[int, int, float], None]] = None,
    should_cancel: Optional[Callable[[], None]] = None,
    inpaint: Any = None,
    pacing: Any = None,
    on_denoised: Optional[Callable[[int, torch.Tensor, torch.Tensor], None]] = None,
    noise_scale: float = 1.0,
    step_endpoints: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run a ComfyUI sampler on the packed audio+video latent.

    ``sampler`` / ``scheduler`` are KSampler names; ``sigmas`` (an explicit
    schedule) overrides them and sets the step count to ``len(sigmas) - 1``.
    ``guidance`` is classifier-free guidance with an empty negative, i.e. the
    model's denoised x0 is scaled by ``guidance``. ``attention_backend`` picks
    the DiT attention kernel for this sample (``""`` = production ladder,
    ``existing`` = plain SDPA, ``comfy_kitchen_int8`` / ``sol_sm75_all_int8``).
    ``step_endpoints`` hands the forward each step's next sigma, which the
    few-step students embed as ``emb_r(r - t)``.

    ``model_fn(video_x, audio_x, sigma, context, payload)`` returns
    ``(video_velocity, audio_velocity)`` in each stream's native units.  The
    audio stream is carried as ``x_audio * sigma_a / sigma_v`` inside the pack,
    exactly like ``MiniMaxH3.forward``.  ``inpaint`` turns each step into
    ComfyUI's ``KSamplerX0Inpaint``; ``pacing`` (an :class:`X0Relay`) makes step
    ``k`` wait for the upstream segment's step-``k`` publish -- the director's
    ``bus.wait(prev, step)`` wavefront -- even when this pass pins no head.
    ``on_denoised(step, video_x0, audio_x0)`` receives the blended x0 in native
    units (the relay source).
    """
    sampler = normalize_sampler(sampler)
    # the DiT reads this thread-local; set it here so every forward in this
    # sample (including repeated model calls inside multi-step samplers) sees it
    set_attention_backend(attention_backend)
    scale = audio_scale(shift_video, shift_audio)
    if sigmas is not None:
        schedule = torch.as_tensor(list(sigmas), dtype=torch.float32)
        total = max(1, len(schedule) - 1)
    else:
        schedule = build_sigmas(scheduler, steps, shift_video, sampler)
        total = max(1, len(schedule) - 1)

    video = video.to(torch.float32)
    audio = audio.to(torch.float32)
    device = video.device
    schedule = schedule.to(device)
    video_shape = tuple(video.shape)
    audio_shape = tuple(audio.shape)
    nv = _numel(video_shape)

    x = _pack(video, audio, nv)

    recorded: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    recorded_sigma: dict[int, float] = {}
    refreshed = [-1]

    def model(x_in: torch.Tensor, sigma_t, step: Optional[int] = None, **kwargs) -> torch.Tensor:
        sigma = float(torch.as_tensor(sigma_t).reshape(-1)[0])
        video_x = x_in[..., :nv].reshape(video_shape)
        audio_x = x_in[..., nv:].reshape(audio_shape)
        # ComfyUI's ``time_shift_sigma`` runs on the fp32 timestep tensor; doing
        # it in double moves t_a (and the fp16 carry) by ~1e-7, which the int8
        # blocks amplify.  Keep the same fp32 arithmetic here.
        sigma_v32 = torch.as_tensor(max(sigma, 1e-6), dtype=torch.float32, device=x_in.device)
        sigma_a32 = (time_shift_sigma(sigma_v32, shift_video, shift_audio)
                     if shift_audio is not None else sigma_v32)
        sigma_v = float(sigma_v32)
        sigma_a = float(sigma_a32)
        carry = float(sigma_a32 / sigma_v32)

        index = 0 if step is None else int(step)
        if refreshed[0] != index:
            # Director bus.wait(prev, step): never advance past the upstream's
            # same step, whether or not this pass pins a head.
            if inpaint is not None:
                inpaint.pace(index + 1, should_cancel=should_cancel)
            elif pacing is not None:
                pacing.wait(index + 1, should_cancel=should_cancel)
            refreshed[0] = index

        # Few-step students embed each step's endpoint r next to t. r is the
        # next sigma of the grid (nearest match, like the node's stage wrapper),
        # so a sampler that evaluates a sigma off the grid still gets the grid's
        # interval end.
        call_payload = payload
        if step_endpoints:
            at = int((schedule - sigma_v32).abs().argmin())
            call_payload = {**payload,
                            "next_sigma": float(schedule[min(at + 1, len(schedule) - 1)])}

        # ComfyUI's model_base casts the packed latent to the compute dtype, and
        # MiniMaxH3.forward applies the audio carry there; the carry-inverse runs
        # in that dtype too. Reproduce both roundings or the sampler drifts.
        fp16_boundary = bool(getattr(getattr(model_fn, "__self__", None), "fp16_exact", False))
        if fp16_boundary:
            # comfy casts these coefficients (computed at fp32) down to fp16
            carry16 = (sigma_a32 / sigma_v32).to(torch.float16)
            k_audio16 = (1.0 + (scale - 1.0) * sigma_a32).to(torch.float16)

        def run_model(video_arg, audio_arg, **model_kwargs):
            if not fp16_boundary:
                video_vel, audio_vel = model_fn(video_arg, audio_arg * carry, sigma, context,
                                                call_payload, **model_kwargs)
                if scale != 1.0:
                    audio_vel = ((1.0 - scale) * (audio_arg * carry)
                                 + (1.0 + (scale - 1.0) * sigma_a) * audio_vel)
                return video_vel, audio_vel
            carried = audio_arg.to(torch.float16) * carry16
            video_vel, audio_vel = model_fn(video_arg.to(torch.float16), carried, sigma,
                                            context, call_payload, **model_kwargs)
            if scale != 1.0:
                audio_vel = (1.0 - scale) * carried + k_audio16 * audio_vel
            return video_vel, audio_vel

        if inpaint is not None:
            video_mask = inpaint.video_mask(sigma)
            audio_mask, audio_mask_q = inpaint.audio_masks()
            clean_video = inpaint.latent_video
            clean_audio = inpaint.latent_audio
            open_video = 1.0 - video_mask
            open_audio = 1.0 - audio_mask
            injected_video = VISUAL_COND_TIMESTEP * clean_video + (1.0 - VISUAL_COND_TIMESTEP) * inpaint.noise_video
            injected_audio = clean_audio * (sigma_v / sigma_a)
            video_in = video_x * video_mask + injected_video * open_video
            blend = (audio_mask_q - audio_mask) / open_audio.clamp(min=1e-6)
            blend = torch.where(audio_mask < 1.0, blend.clamp(0.0, 1.0), torch.zeros_like(blend))
            audio_in = audio_x * audio_mask + (injected_audio + blend * (audio_x - injected_audio)) * open_audio
            if os.environ.get("H3SVC_INPAINT_PROBE"):
                w = min(7, int(video_in.shape[2]))

                def _row(t):
                    return ",".join("%.6g" % v for v in
                                    t.detach().float()[0, 0, :w, 0, 0].cpu().tolist())

                print(f"[iprobe] svc step={index + 1} T={video_in.shape[2]}"
                      f" sigma={sigma:.6g} dtype={video_in.dtype}"
                      f" vmask={_row(video_mask)}"
                      f" amask={','.join('%.4g' % v for v in audio_mask_q.detach().float().reshape(-1)[:6].cpu().tolist())}"
                      f" x={_row(video_in)} clean={_row(clean_video)}"
                      f" noise={_row(inpaint.noise_video)}", flush=True)
                if index == 0:
                    ticks = (0, 16, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 44, 48, 80)

                    def _a(t):
                        x = t.detach().float()[0, 0, 0]
                        n = int(x.shape[-1])
                        return ",".join("%.6g" % float(x[min(i, n - 1)]) for i in ticks)

                    print(f"[iprobe] svc1 T={video_in.shape[2]} aticks={list(ticks)}"
                          f" vx={_row(video_x)} vclean={_row(clean_video)}"
                          f" vnoise={_row(inpaint.noise_video)}"
                          f" ax={_a(audio_x)} aclean={_a(clean_audio)}"
                          f" amask={_a(audio_mask)} amaskq={_a(audio_mask_q)}", flush=True)
            video_vel, audio_vel = run_model(video_in, audio_in,
                                             denoise_mask=video_mask, audio_denoise_mask=audio_mask_q)
            den_v = (video_in - sigma * video_vel.float()) * guidance
            den_a = (audio_in - sigma * audio_vel.float()) * guidance
            den_v = den_v * video_mask + clean_video * open_video
            den_a = den_a * audio_mask + (clean_audio * scale) * open_audio
        else:
            video_vel, audio_vel = run_model(video_x, audio_x)
            den_v = (video_x - sigma * video_vel.float()) * guidance
            den_a = (audio_x - sigma * audio_vel.float()) * guidance

        if step is not None and int(step) not in recorded:
            recorded[int(step)] = (den_v, den_a / scale)
            recorded_sigma[int(step)] = sigma
        return _pack(den_v, den_a, nv)

    def callback(d) -> None:
        if should_cancel is not None:
            should_cancel()
        index = int(d.get("i", 0))
        if _STEP_X_HASH:
            from . import fingerprint as _fp
            flat = d.get("x")
            if flat is not None:
                _v = flat[..., :nv].reshape(video_shape)
                _a = flat[..., nv:].reshape(audio_shape)
                print(f"[hash] pass1.xin step={index + 1} "
                      f"v={_fp.digest(_v)} a={_fp.digest(_a)}", flush=True)
            if index < 2 and d.get("denoised") is not None:
                torch.save(d["denoised"].detach().to("cpu"),
                           os.path.join(os.environ.get("H3SVC_STEP_X_DIR", "."),
                                        f"_six_svc_step{index + 1}_x0.pt"))
        done = recorded.get(index)
        if on_denoised is not None and done is not None:
            on_denoised(index + 1, done[0], done[1])
        if on_step is not None:
            sigma = recorded_sigma.get(
                index, float(schedule[index]) if index < len(schedule) else 0.0)
            on_step(index + 1, total, sigma)

    fn = _SAMPLE_FUNCTIONS[sampler]
    x = fn(model, x, schedule, seed=seed, callback=callback, shift=shift_video, noise_scale=noise_scale)
    x = x / (1.0 - schedule[-1])
    video_out, audio_out = _unpack(x, video_shape, audio_shape, nv)
    return video_out, audio_out / scale
