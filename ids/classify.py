"""Infer the most likely attack type behind a detection.

The mapping is deliberately simple and explainable: it looks at which checks
fired and at a few window features (bus rate, how dominant the ID is, whether
the payload was seen before).
"""
from __future__ import annotations

from collections import deque

from ids.features import FEATURE_NAMES

_F = {name: i for i, name in enumerate(FEATURE_NAMES)}
FLOOD_RATE = 1.8      # window frame rate / expected rate
FLOOD_ID_SHARE = 5.0  # this ID's window count / its expected count


class PayloadMemory:
    """Recently seen (ID, payload) pairs of accepted frames, for replay hints."""

    def __init__(self, horizon_s: float = 300.0):
        self.horizon_s = horizon_s
        self._seen: dict[tuple[int, bytes], float] = {}
        self._order: deque[tuple[float, tuple[int, bytes]]] = deque()

    def add(self, t: float, arb_id: int, data: bytes) -> None:
        key = (arb_id, data)
        self._seen[key] = t
        self._order.append((t, key))
        while self._order and self._order[0][0] < t - self.horizon_s:
            old_t, old_key = self._order.popleft()
            if self._seen.get(old_key) == old_t:
                del self._seen[old_key]

    def seen(self, arb_id: int, data: bytes) -> bool:
        return (arb_id, data) in self._seen


def infer_attack_type(reasons: tuple[str, ...], feats: list[float], replayed: bool) -> str:
    """Map fired checks plus context features to an attack type name."""
    r = set(reasons)
    rate = feats[_F["win_rate_ratio"]]
    id_share = feats[_F["win_id_ratio"]]
    if "missing" in r:
        return "flooding" if rate > FLOOD_RATE else "suppression"
    if "too_fast_unknown" in r:
        return "flooding"
    if "unknown_id" in r:
        return "flooding" if id_share > FLOOD_ID_SHARE and rate > FLOOD_RATE else "fuzzing"
    if r & {"dlc_mismatch", "checksum", "reserved_nonzero"}:
        return "fuzzing"
    if "too_early" in r:
        if rate > FLOOD_RATE and id_share > FLOOD_ID_SHARE:
            return "flooding"
        return "replay" if replayed else "spoofing"
    if r & {"signal_range", "consistency", "byte_range"}:
        return "replay" if replayed else "spoofing"
    # ML-only detection: fall back on the feature pattern.
    if rate > FLOOD_RATE and id_share > FLOOD_ID_SHARE:
        return "flooding"
    if feats[_F["win_new_id_frac"]] > 0 or feats[_F["dlc_dev"]] > 0:
        return "fuzzing"
    if replayed:
        return "replay"
    return "spoofing"
