"""Structured alerts, de-duplication into episodes, and JSONL logging."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import IO


@dataclass(slots=True)
class Alert:
    """One alert episode, reported when it starts.

    ``timestamp`` is when the detector raised the alert (for ML layers that is
    when the scoring window closed); ``frame_timestamp`` is the offending
    frame's timestamp.
    """

    timestamp: float
    detector: str
    attack_type: str
    arb_id: int
    confidence: float
    reasons: tuple[str, ...]
    frame_timestamp: float

    def to_dict(self) -> dict:
        d = asdict(self)
        d["arb_id"] = f"0x{self.arb_id:03X}"
        d["reasons"] = list(self.reasons)
        d["confidence"] = round(self.confidence, 3)
        return d


class AlertManager:
    """Collapses per-frame detections into alert episodes.

    A new alert is emitted for a (detector, attack type) pair only if that pair
    has been quiet for ``cooldown`` seconds, so a 5 s flood yields one alert,
    not 15 000.
    """

    def __init__(self, cooldown: float = 1.0, sink: "JsonlAlertSink | None" = None):
        self.cooldown = cooldown
        self.sink = sink
        self.alerts: list[Alert] = []
        self._last: dict[tuple[str, str], float] = {}

    def observe(self, detector: str, attack_type: str, arb_id: int, t_detect: float,
                t_frame: float, confidence: float, reasons: tuple[str, ...]) -> Alert | None:
        key = (detector, attack_type)
        last = self._last.get(key)
        self._last[key] = t_detect
        if last is not None and t_detect - last < self.cooldown:
            return None
        alert = Alert(t_detect, detector, attack_type, arb_id, confidence, reasons, t_frame)
        self.alerts.append(alert)
        if self.sink is not None:
            self.sink.write(alert)
        return alert


class JsonlAlertSink:
    """Append alerts to a JSON-lines file (one object per line)."""

    def __init__(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._fh: IO[str] = Path(path).open("w")

    def write(self, alert: Alert) -> None:
        self._fh.write(json.dumps(alert.to_dict()) + "\n")
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()
