"""Fuzzing: random arbitration IDs, DLCs and payloads."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from attacks.base import Attack
from sim.bus import TxRequest


@dataclass
class FuzzAttack(Attack):
    """Inject random frames at ``rate_hz``.

    With ``known_ids_only`` the fuzzer only uses IDs present on the bus
    (payload fuzzing), which defeats a plain ID whitelist.
    """

    rate_hz: float = 200.0
    known_ids_only: bool = False
    random_dlc: bool = True

    kind = "fuzzing"

    def inject(self, requests: list[TxRequest], rng: np.random.Generator) -> list[TxRequest]:
        known = sorted({r.arb_id for r in requests if r.label == 0})
        out = []
        for t in self._times(self.rate_hz, rng):
            arb_id = int(rng.choice(known)) if self.known_ids_only else int(rng.integers(0, 0x800))
            dlc = int(rng.integers(0, 9)) if self.random_dlc else 8
            data = rng.integers(0, 256, size=dlc, dtype=np.uint8).tobytes()
            out.append(self._request(t, arb_id, data))
        return out
