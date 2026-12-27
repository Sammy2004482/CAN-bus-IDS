"""CAN frame representation and labelled-CSV I/O shared by every component.

A logged frame carries the fields a real capture would have (timestamp,
arbitration ID, DLC, data bytes) plus the ground-truth ``label`` (0 = normal,
1 = attack) and ``attack`` type name used only for evaluation.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

NORMAL = "normal"

CSV_HEADER = ["timestamp", "arb_id", "dlc", "data", "label", "attack"]


@dataclass(slots=True)
class Frame:
    """One CAN 2.0A frame as seen on the bus."""

    timestamp: float
    arb_id: int
    dlc: int
    data: bytes
    label: int = 0
    attack: str = NORMAL

    def to_row(self) -> list[str]:
        """Serialise to a CSV row (ID and data in hex)."""
        return [
            f"{self.timestamp:.6f}",
            f"{self.arb_id:03X}",
            str(self.dlc),
            self.data.hex(" ").upper(),
            str(self.label),
            self.attack,
        ]

    @classmethod
    def from_row(cls, row: dict[str, str]) -> "Frame":
        """Parse a row produced by :meth:`to_row`."""
        return cls(
            timestamp=float(row["timestamp"]),
            arb_id=int(row["arb_id"], 16),
            dlc=int(row["dlc"]),
            data=bytes.fromhex(row["data"]),
            label=int(row.get("label", 0) or 0),
            attack=row.get("attack", NORMAL) or NORMAL,
        )


def write_csv(frames: Iterable[Frame], path: str | Path) -> None:
    """Write frames to a labelled CSV log."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(CSV_HEADER)
        for frame in frames:
            writer.writerow(frame.to_row())


def read_csv(path: str | Path) -> list[Frame]:
    """Read a labelled CSV log written by :func:`write_csv`."""
    with Path(path).open(newline="") as fh:
        return [Frame.from_row(row) for row in csv.DictReader(fh)]
