"""Online feature extraction for the ML layer.

Features are computed frame by frame from bounded state, so the exact same
code runs offline (evaluation) and live (streaming). Each frame gets:

==========================  ===================================================
``dt_id_log_ratio``         log(inter-arrival since previous same-ID frame / period)
``dt_global_ms``            time since the previous frame of any ID
``win_rate_ratio``          frames in the sliding window / expected frames
``win_id_ratio``            this ID's count in the window / its expected count
``win_id_entropy``          Shannon entropy (bits) of the ID distribution in window
``win_new_id_frac``         fraction of window frames whose ID is not in the profile
``payload_entropy``         Shannon entropy (bits) of the payload bytes
``delta_sum``               sum |byte delta| vs previous same-ID frame
``delta_max``               max |byte delta| vs previous same-ID frame
``delta_bits``              Hamming distance (bits) vs previous same-ID frame
``payload_zmax``            max per-byte |z| vs the ID's learned byte mean/std
``dlc_dev``                 |DLC - the ID's normal DLC|
==========================  ===================================================

IDs that are not in the profile have no period or byte statistics; they are
scored against the fastest known period and get a saturated ``payload_zmax``.
"""
from __future__ import annotations

import math
from collections import Counter, deque

import numpy as np

from ids.profile import TrafficProfile
from sim.frame import Frame

FEATURE_NAMES = (
    "dt_id_log_ratio", "dt_global_ms", "win_rate_ratio", "win_id_ratio",
    "win_id_entropy", "win_new_id_frac", "payload_entropy", "delta_sum",
    "delta_max", "delta_bits", "payload_zmax", "dlc_dev",
)
Z_CAP = 20.0
_LOG2 = [0.0] + [math.log2(i) for i in range(1, 4096)]


def _entropy(counts, total: int) -> float:
    if total <= 0:
        return 0.0
    return math.log2(total) - sum(c * _LOG2[c] for c in counts if c) / total


class FeatureExtractor:
    """Stateful per-frame feature computation over a sliding time window."""

    def __init__(self, profile: TrafficProfile, window_s: float = 0.1):
        self.profile = profile
        self.window_s = window_s
        self.expected_in_window = profile.expected_rate * window_s
        self.fastest = profile.fastest_period
        self._period = {i: s.period for i, s in profile.ids.items()}
        self._dlc = {i: s.dlc for i, s in profile.ids.items()}
        self._mean = {i: s.byte_mean for i, s in profile.ids.items()}
        self._inv_std = {i: [1.0 / (sd + 1.0) for sd in s.byte_std] for i, s in profile.ids.items()}
        self._window: deque[tuple[float, int]] = deque()
        self._win_counts: Counter = Counter()
        self._win_unknown = 0
        self._last_t: dict[int, float] = {}
        self._last_data: dict[int, bytes] = {}
        self._prev_t: float | None = None

    def update(self, frame: Frame) -> list[float]:
        """Consume one frame and return its feature vector."""
        t, arb_id, data = frame.timestamp, frame.arb_id, frame.data
        known = arb_id in self._period

        win = self._window
        counts = self._win_counts
        while win and win[0][0] <= t - self.window_s:
            _, old = win.popleft()
            counts[old] -= 1
            if counts[old] == 0:
                del counts[old]
            if old not in self._period:
                self._win_unknown -= 1
        win.append((t, arb_id))
        counts[arb_id] += 1
        if not known:
            self._win_unknown += 1
        n_win = len(win)

        period = self._period.get(arb_id, self.fastest)
        prev_t = self._last_t.get(arb_id)
        dt_id = (t - prev_t) if prev_t is not None else period
        dt_id_log_ratio = math.log(max(dt_id, 1e-6) / period)
        dt_global_ms = 1e3 * (t - self._prev_t) if self._prev_t is not None else 1e3 * self.fastest
        self._prev_t = t
        self._last_t[arb_id] = t

        win_rate_ratio = n_win / self.expected_in_window
        win_id_ratio = counts[arb_id] / max(self.window_s / period, 1.0)
        win_id_entropy = _entropy(counts.values(), n_win)
        win_new_id_frac = self._win_unknown / n_win

        dlc = len(data)
        payload_entropy = _entropy(Counter(data).values(), dlc)

        prev = self._last_data.get(arb_id)
        if prev is None:
            delta_sum = delta_max = delta_bits = 0.0
        else:
            n = min(dlc, len(prev))
            diffs = [abs(data[i] - prev[i]) for i in range(n)]
            delta_sum = float(sum(diffs)) + 255.0 * abs(dlc - len(prev))
            delta_max = float(max(diffs)) if diffs else 0.0
            delta_bits = float(sum((data[i] ^ prev[i]).bit_count() for i in range(n)))
        self._last_data[arb_id] = data

        if known:
            mean, inv = self._mean[arb_id], self._inv_std[arb_id]
            zmax = 0.0
            for i in range(dlc):
                z = abs(data[i] - mean[i]) * inv[i]
                if z > zmax:
                    zmax = z
            zmax = min(zmax, Z_CAP)
            dlc_dev = float(abs(dlc - self._dlc[arb_id]))
        else:
            zmax = Z_CAP
            dlc_dev = 8.0

        return [dt_id_log_ratio, dt_global_ms, win_rate_ratio, win_id_ratio, win_id_entropy,
                win_new_id_frac, payload_entropy, delta_sum, delta_max, delta_bits, zmax, dlc_dev]


def extract_features(frames: list[Frame], profile: TrafficProfile,
                     window_s: float = 0.1) -> np.ndarray:
    """Feature matrix (n_frames x n_features) for a time-ordered capture."""
    fx = FeatureExtractor(profile, window_s)
    return np.array([fx.update(f) for f in frames], dtype=float).reshape(-1, len(FEATURE_NAMES))
