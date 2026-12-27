"""Flooding / denial of service: saturate the bus with a high-priority ID."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from attacks.base import Attack
from sim.bus import TxRequest


@dataclass
class FloodAttack(Attack):
    """Inject ``arb_id`` at ``rate_hz``. ID 0x000 wins every arbitration."""

    arb_id: int = 0x000
    rate_hz: float = 3000.0
    payload: bytes = field(default=bytes(8))

    kind = "flooding"

    def inject(self, requests: list[TxRequest], rng: np.random.Generator) -> list[TxRequest]:
        return [self._request(t, self.arb_id, self.payload) for t in self._times(self.rate_hz, rng)]
