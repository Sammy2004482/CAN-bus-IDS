"""Throughput and CPU cost of each detection stage.

CAN at 500 kbit/s carries at most ~4,000 full (8-byte) frames per second and
~8,000 empty ones, so each stage is compared against that budget.
"""
from __future__ import annotations

import time

import numpy as np
import psutil

from ids.features import FeatureExtractor
from ids.ml_models import ScoredModel
from ids.profile import TrafficProfile
from ids.rules import RuleDetector
from ids.stream_detector import StreamDetector
from ids.timing import TimingDetector
from sim.frame import Frame


def _measure(fn, n_items: int) -> dict:
    proc = psutil.Process()
    cpu0 = proc.cpu_times()
    wall0 = time.perf_counter()
    fn()
    wall = time.perf_counter() - wall0
    cpu1 = proc.cpu_times()
    cpu = (cpu1.user - cpu0.user) + (cpu1.system - cpu0.system)
    return {"frames": n_items, "seconds": wall, "fps": n_items / wall if wall else None,
            "cpu_seconds": cpu, "cpu_util_pct": 100.0 * cpu / wall if wall else None,
            "us_per_frame": 1e6 * wall / n_items if n_items else None}


def run_benchmarks(frames: list[Frame], profile: TrafficProfile,
                   models: dict[str, ScoredModel], window_s: float = 0.05) -> dict:
    """Time each stage on ``frames`` (single process, single thread)."""
    out = {}
    rules = RuleDetector(profile)
    out["rules"] = _measure(lambda: [rules.check(f) for f in frames], len(frames))
    timing = TimingDetector(profile)

    def _timing():
        for f in frames:
            timing.check(f)
            timing.check_missing(f.timestamp)
    out["timing"] = _measure(_timing, len(frames))
    fx = FeatureExtractor(profile)
    feats = []
    out["features"] = _measure(lambda: feats.extend(fx.update(f) for f in frames), len(frames))
    X = np.asarray(feats)
    per_window = max(int(profile.expected_rate * window_s), 1)
    for name, model in models.items():
        def _score(model=model):
            for i in range(0, len(X), per_window):
                model.score(X[i:i + per_window])
        out[f"{name}_windowed"] = _measure(_score, len(X))
    for name in models:
        det = StreamDetector(profile, {name: models[name]}, window_s=window_s)
        out[f"pipeline_rules+timing+{name}"] = _measure(lambda det=det: det.run_frames(frames),
                                                          len(frames))
    det = StreamDetector(profile, {}, window_s=window_s)
    out["pipeline_rules+timing"] = _measure(lambda: det.run_frames(frames), len(frames))
    return out
