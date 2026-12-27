"""Traffic profile learned from attack-free training traffic.

The profile is the only thing the rule, timing and feature layers know about
"normal": which IDs exist, their DLC, their send period and inter-arrival
spread, and per-byte payload statistics. It is learned from clean frames only
(enforced) and can be saved as JSON.
"""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from sim.frame import Frame


@dataclass
class IdStats:
    """Statistics for one arbitration ID."""

    count: int
    period: float        # median inter-arrival time
    dt_min: float
    dt_q001: float       # 0.1 % quantile of inter-arrival time
    dt_q999: float
    dt_max: float
    dlc: int             # most common DLC
    byte_min: list[int]
    byte_max: list[int]
    byte_mean: list[float]
    byte_std: list[float]


@dataclass
class TrafficProfile:
    """Everything the detectors learn from normal traffic."""

    ids: dict[int, IdStats]
    duration: float

    @property
    def expected_rate(self) -> float:
        """Expected total frames per second."""
        return sum(1.0 / s.period for s in self.ids.values())

    @property
    def fastest_period(self) -> float:
        return min(s.period for s in self.ids.values())

    @property
    def lowest_id(self) -> int:
        return min(self.ids)

    @classmethod
    def learn(cls, frames: list[Frame], min_count: int = 20) -> "TrafficProfile":
        """Learn the profile from clean frames.

        Raises ``ValueError`` if any frame is labelled as an attack, so an
        unsupervised pipeline can never silently train on attack traffic.
        """
        if any(f.label for f in frames):
            raise ValueError("profile must be learned from attack-free traffic only")
        times: dict[int, list[float]] = defaultdict(list)
        payloads: dict[int, list[bytes]] = defaultdict(list)
        dlcs: dict[int, list[int]] = defaultdict(list)
        for f in frames:
            times[f.arb_id].append(f.timestamp)
            payloads[f.arb_id].append(f.data)
            dlcs[f.arb_id].append(f.dlc)
        ids = {}
        for arb_id, ts in times.items():
            if len(ts) < min_count:
                continue
            dt = np.diff(np.asarray(ts))
            dlc = int(np.bincount(dlcs[arb_id]).argmax())
            mat = np.array([list(p.ljust(8, b"\0")[:8]) for p in payloads[arb_id]], dtype=float)
            ids[arb_id] = IdStats(
                count=len(ts),
                period=float(np.median(dt)),
                dt_min=float(dt.min()),
                dt_q001=float(np.quantile(dt, 0.001)),
                dt_q999=float(np.quantile(dt, 0.999)),
                dt_max=float(dt.max()),
                dlc=dlc,
                byte_min=[int(v) for v in mat.min(axis=0)],
                byte_max=[int(v) for v in mat.max(axis=0)],
                byte_mean=[float(v) for v in mat.mean(axis=0)],
                byte_std=[float(v) for v in mat.std(axis=0)],
            )
        duration = frames[-1].timestamp - frames[0].timestamp if frames else 0.0
        return cls(ids=ids, duration=duration)

    def save(self, path: str | Path) -> None:
        payload = {"duration": self.duration,
                   "ids": {f"{k:03X}": asdict(v) for k, v in sorted(self.ids.items())}}
        Path(path).write_text(json.dumps(payload, indent=1))

    @classmethod
    def load(cls, path: str | Path) -> "TrafficProfile":
        raw = json.loads(Path(path).read_text())
        return cls(ids={int(k, 16): IdStats(**v) for k, v in raw["ids"].items()},
                   duration=raw["duration"])
