"""Layer 1: rule-based detection (fast, explainable, stateless-ish).

Checks, in order:

* ``unknown_id``       - arbitration ID not in the whitelist learned from training
* ``dlc_mismatch``     - DLC differs from the ID's normal DLC
* ``checksum``         - E2E checksum invalid (when the DBC defines one)
* ``reserved_nonzero`` - bytes the DBC marks unused are not zero
* ``signal_range``     - decoded signal outside its DBC physical range
* ``byte_range``       - (no DBC for this ID) byte outside the learned range
* ``consistency``      - cross-message plausibility, e.g. vehicle speed must
  agree with the mean wheel speed

Rules that need the DBC use :mod:`sim.ecus` by default; pass ``ecus={}`` to run
the purely learned rule set (e.g. on a public dataset without a DBC).
"""
from __future__ import annotations

from dataclasses import dataclass

from ids.profile import TrafficProfile
from ids.verdict import CLEAN, Verdict
from sim.ecus import ECU_BY_ID, EcuSpec
from sim.frame import Frame


@dataclass
class ConsistencyRule:
    """``check_id``'s signal must match a value derived from ``ref_id``."""

    check_id: int
    check_signal: str
    ref_id: int
    ref_signals: tuple[str, ...]
    abs_tol: float
    rel_tol: float
    max_age: float = 0.1

    def reference(self, values: dict[str, float]) -> float:
        return sum(values[s] for s in self.ref_signals) / len(self.ref_signals)


DEFAULT_CONSISTENCY = (
    ConsistencyRule(0x0B4, "speed_kph", 0x1A0,
                    ("wheel_fl", "wheel_fr", "wheel_rl", "wheel_rr"), abs_tol=4.0, rel_tol=0.05),
)


class RuleDetector:
    """Whitelist, DLC, payload-range and plausibility checks per frame."""

    name = "rules"

    def __init__(self, profile: TrafficProfile, ecus: dict[int, EcuSpec] | None = None,
                 consistency: tuple[ConsistencyRule, ...] | None = None,
                 byte_margin: float = 0.1):
        self.profile = profile
        self.ecus = ECU_BY_ID if ecus is None else ecus
        self.consistency = DEFAULT_CONSISTENCY if consistency is None and self.ecus else (consistency or ())
        self._reserved = {i: e.reserved_bytes() for i, e in self.ecus.items()}
        self._byte_lo: dict[int, list[float]] = {}
        self._byte_hi: dict[int, list[float]] = {}
        for arb_id, st in profile.ids.items():
            lo, hi = [], []
            for bmin, bmax in zip(st.byte_min, st.byte_max):
                margin = byte_margin * (bmax - bmin) + 1
                lo.append(bmin - margin)
                hi.append(bmax + margin)
            self._byte_lo[arb_id], self._byte_hi[arb_id] = lo, hi
        self._last_ref: dict[int, tuple[float, float]] = {}  # rule index -> (t, ref value)

    def check(self, frame: Frame) -> Verdict:
        stats = self.profile.ids.get(frame.arb_id)
        if stats is None:
            return Verdict(True, 1.0, ("unknown_id",))
        if frame.dlc != stats.dlc:
            return Verdict(True, 1.0, ("dlc_mismatch",))
        reasons: list[str] = []
        ecu = self.ecus.get(frame.arb_id)
        data = frame.data
        if ecu is not None:
            if ecu.checksum_byte is not None and data[ecu.checksum_byte] != ecu.checksum(data):
                reasons.append("checksum")
            if any(data[i] for i in self._reserved[frame.arb_id]):
                reasons.append("reserved_nonzero")
            values = ecu.decode(data)
            for sig in ecu.signals:
                v = values[sig.name]
                if v < sig.minimum or v > sig.maximum:
                    reasons.append("signal_range")
                    break
            for idx, rule in enumerate(self.consistency):
                if frame.arb_id == rule.ref_id:
                    self._last_ref[idx] = (frame.timestamp, rule.reference(values))
                elif frame.arb_id == rule.check_id and idx in self._last_ref:
                    t_ref, ref = self._last_ref[idx]
                    if frame.timestamp - t_ref <= rule.max_age:
                        tol = rule.abs_tol + rule.rel_tol * abs(ref)
                        if abs(values[rule.check_signal] - ref) > tol:
                            reasons.append("consistency")
        else:
            lo, hi = self._byte_lo[frame.arb_id], self._byte_hi[frame.arb_id]
            for i, b in enumerate(data):
                if b < lo[i] or b > hi[i]:
                    reasons.append("byte_range")
                    break
        if reasons:
            return Verdict(True, 1.0, tuple(reasons))
        return CLEAN
