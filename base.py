"""Common attack interface.

An attack is a transformation of the list of transmit requests *before* bus
arbitration: it can add malicious requests (label 1) and/or remove genuine
ones. Running the transformed list through :class:`sim.bus.CanBus` then yields
a capture where every attacker frame is labelled at the frame level.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import ClassVar

import numpy as np

from sim.bus import TxRequest


@dataclass
class Attack:
    """Base class: an attack active during ``[start, start + duration)``."""

    start: float
    duration: float

    kind: ClassVar[str] = "attack"

    @property
    def end(self) -> float:
        return self.start + self.duration

    def apply(self, requests: list[TxRequest], rng: np.random.Generator) -> list[TxRequest]:
        """Return a new request list with this attack applied."""
        return requests + self.inject(requests, rng)

    def inject(self, requests: list[TxRequest], rng: np.random.Generator) -> list[TxRequest]:
        """Malicious requests to add (override for injection attacks)."""
        return []

    def describe(self) -> dict:
        """JSON-serialisable description of the attack instance."""
        desc = {"kind": self.kind}
        for key, value in asdict(self).items():
            if isinstance(value, bytes):
                value = value.hex()
            desc[key] = value
        desc["end"] = self.end
        return desc

    def _request(self, t: float, arb_id: int, data: bytes) -> TxRequest:
        return TxRequest(float(t), arb_id, len(data), data, f"attacker:{self.kind}", 1, self.kind)

    def _times(self, rate_hz: float, rng: np.random.Generator) -> np.ndarray:
        """Injection times at ``rate_hz`` with 5% jitter inside the window."""
        period = 1.0 / rate_hz
        t = self.start + np.arange(0.0, self.duration, period)
        return np.clip(t + rng.normal(0.0, 0.05 * period, size=len(t)), self.start, self.end)
