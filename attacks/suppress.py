"""Suppression: silence a legitimate ECU (e.g. forced bus-off).

No malicious frames are sent, so there is nothing to label at the frame
level; detection is measured at the event level (time to first alert).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from attacks.base import Attack
from sim.bus import TxRequest


@dataclass
class SuppressAttack(Attack):
    """Drop every genuine ``target_id`` frame inside the attack window."""

    target_id: int = 0x0C0

    kind = "suppression"

    def apply(self, requests: list[TxRequest], rng: np.random.Generator) -> list[TxRequest]:
        return [
            r for r in requests
            if not (r.arb_id == self.target_id and r.label == 0 and self.start <= r.ready < self.end)
        ]
