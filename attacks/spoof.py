"""Spoofing / injection: valid ID, well-formed payload, false signal values.

The attacker sniffs the most recent genuine frame of the target ID, decodes
it with the (leaked or reverse-engineered) DBC, overwrites chosen signals,
and re-encodes it with the next alive counter and a valid checksum. It sends
faster than the genuine ECU so receivers mostly act on the forged value.
"""
from __future__ import annotations

import bisect
from dataclasses import dataclass, field

import numpy as np

from attacks.base import Attack
from sim.bus import TxRequest
from sim.ecus import ECU_BY_ID


@dataclass
class SpoofAttack(Attack):
    """Forge ``target_id`` frames at ``rate_hz``.

    ``set_values`` pins signals to fixed values; ``offsets`` adds to the
    genuine value (e.g. ``{"speed_kph": 40}`` reports 40 km/h too fast).
    """

    target_id: int = 0x0B4
    rate_hz: float = 100.0
    set_values: dict[str, float] = field(default_factory=dict)
    offsets: dict[str, float] = field(default_factory=lambda: {"speed_kph": 40.0})

    kind = "spoofing"

    def inject(self, requests: list[TxRequest], rng: np.random.Generator) -> list[TxRequest]:
        ecu = ECU_BY_ID[self.target_id]
        genuine = [r for r in requests if r.arb_id == self.target_id and r.label == 0]
        times = [r.ready for r in genuine]
        out = []
        for t in self._times(self.rate_hz, rng):
            idx = bisect.bisect_right(times, t) - 1
            if idx < 0:
                continue
            last = genuine[idx].data
            values = ecu.decode(last)
            for name, value in self.set_values.items():
                values[name] = value
            for name, delta in self.offsets.items():
                values[name] = values[name] + delta
            counter = ecu.counter(last)
            data = ecu.encode(values, counter=(counter or 0) + 1)
            out.append(self._request(t, self.target_id, data))
        return out
