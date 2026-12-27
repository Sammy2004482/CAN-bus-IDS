"""Replay: re-send previously captured legitimate frames at the wrong time."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from attacks.base import Attack
from sim.bus import TxRequest


@dataclass
class ReplayAttack(Attack):
    """Replay genuine traffic captured ``offset_s`` seconds earlier.

    The captured window has the same length as the attack and keeps its
    original relative timing. ``ids`` restricts the replay to some IDs
    (``None`` replays everything that was captured).
    """

    offset_s: float = 20.0
    ids: list[int] | None = None

    kind = "replay"

    def inject(self, requests: list[TxRequest], rng: np.random.Generator) -> list[TxRequest]:
        cap_start = self.start - self.offset_s
        cap_end = cap_start + self.duration
        wanted = set(self.ids) if self.ids else None
        return [
            self._request(r.ready + self.offset_s, r.arb_id, r.data)
            for r in requests
            if r.label == 0 and cap_start <= r.ready < cap_end
            and (wanted is None or r.arb_id in wanted)
        ]
