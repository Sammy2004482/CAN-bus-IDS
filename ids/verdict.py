"""Per-frame detector output."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True, frozen=True)
class Verdict:
    """Result of checking one frame.

    ``score`` is in [0, 1] (higher = more suspicious); ``reasons`` names the
    checks that fired, which drive attack-type inference and alert text.
    """

    flagged: bool
    score: float = 0.0
    reasons: tuple[str, ...] = ()


CLEAN = Verdict(False, 0.0, ())
