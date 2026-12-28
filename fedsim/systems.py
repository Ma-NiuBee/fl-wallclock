"""Wall-clock time model: compute + downlink + uplink per selected client."""
from dataclasses import dataclass
import numpy as np


@dataclass
class ClientProfile:
    speed: float        # relative compute speed, median 1.0
    bw_up_mb: float     # MB/s
    bw_down_mb: float   # MB/s


def make_profiles(n, speed_sigma, bw_sigma, slow_frac, slow_factor, median_bw_mb, seed):
    rng = np.random.default_rng(seed + 777)
    speeds = rng.lognormal(mean=0.0, sigma=speed_sigma, size=n)
    bw = rng.lognormal(mean=np.log(median_bw_mb), sigma=bw_sigma, size=n)
    n_slow = int(round(slow_frac * n))
    if n_slow > 0:
        speeds[:n_slow] = speeds[:n_slow] * slow_factor
    return [ClientProfile(float(speeds[i]), float(bw[i]), float(bw[i])) for i in range(n)]


def model_numel(model):
    return int(sum(p.numel() for p in model.parameters()))


def dense_bytes(numel):
    """fp32 full model / dense delta."""
    return int(numel) * 4


def compressed_bytes(numel, keep_ratio):
    """Top-k payload: fp32 value + int32 index per kept coordinate; dense when keep>=1."""
    if keep_ratio >= 1.0:
        return dense_bytes(numel)
    return int(round(numel * keep_ratio)) * 8


def compute_seconds(n_samples, epochs, t_per_sample, speed):
    return float(n_samples) * epochs * t_per_sample / max(speed, 1e-9)


def comm_seconds(nbytes, bw_mb):
    return float(nbytes) / (max(bw_mb, 1e-9) * 1e6)
