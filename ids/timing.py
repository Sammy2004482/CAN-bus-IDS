"""Layer 2: timing-based detection against each ID's learned period.

* ``too_early`` - a frame arrives sooner after the last *accepted* frame of its
  ID than normal traffic ever does. Comparing against the last accepted frame
  (not simply the previous one) means an injected frame does not also make the
  next genuine frame look early. Catches injection, spoofing, replay, and
  flooding with a known ID.
* ``too_fast_unknown`` - an ID that is not in the profile repeats faster than
  any legitimate message (flooding with an unknown ID).
* ``missing`` - an ID has not been seen for several periods. This is not tied
  to a frame, so it is reported as an event (suppression, starvation by a
  flood).
"""
from __future__ import annotations

from dataclasses import dataclass

from ids.profile import TrafficProfile
from ids.verdict import CLEAN, Verdict
from sim.frame import Frame


@dataclass(slots=True)
class MissingEvent:
    """An expected periodic ID went silent."""

    timestamp: float
    arb_id: int
    silent_for: float
    period: float


class TimingDetector:
    """Inter-arrival and missing-message checks per arbitration ID."""

    name = "timing"

    def __init__(self, profile: TrafficProfile, early_slack: float = 0.85,
                 missing_periods: float = 2.5, missing_check_interval: float = 0.005):
        self.profile = profile
        self.early = {i: s.dt_q001 * early_slack for i, s in profile.ids.items()}
        self.timeout = {i: max(missing_periods * s.period, 1.25 * s.dt_max)
                        for i, s in profile.ids.items()}
        self.unknown_min_dt = min(self.early.values())
        self.missing_check_interval = missing_check_interval
        self._last_ok: dict[int, float] = {}
        self._last_unknown: dict[int, float] = {}
        self._silent: set[int] = set()
        self._next_missing_check = 0.0

    def check(self, frame: Frame) -> Verdict:
        t = frame.timestamp
        arb_id = frame.arb_id
        early = self.early.get(arb_id)
        if early is None:
            prev = self._last_unknown.get(arb_id)
            self._last_unknown[arb_id] = t
            if prev is not None and t - prev < self.unknown_min_dt:
                return Verdict(True, 1.0 - (t - prev) / self.unknown_min_dt, ("too_fast_unknown",))
            return CLEAN
        self._silent.discard(arb_id)
        prev = self._last_ok.get(arb_id)
        if prev is not None and t - prev < early:
            return Verdict(True, 1.0 - (t - prev) / early, ("too_early",))
        self._last_ok[arb_id] = t
        return CLEAN

    def check_missing(self, now: float) -> list[MissingEvent]:
        """Report IDs that went silent (once per silence episode)."""
        if now < self._next_missing_check:
            return []
        self._next_missing_check = now + self.missing_check_interval
        events = []
        for arb_id, last in self._last_ok.items():
            if arb_id in self._silent:
                continue
            silent = now - last
            if silent > self.timeout[arb_id]:
                self._silent.add(arb_id)
                events.append(MissingEvent(now, arb_id, silent, self.profile.ids[arb_id].period))
        return events
