"""Loaders for public CAN intrusion datasets.

HCRL Car-Hacking dataset (https://ocslab.hksecurity.net/Datasets/car-hacking-dataset)
attack files are CSV rows without a header::

    1478198376.389427,0316,8,05,21,68,09,21,21,00,6f,R

i.e. timestamp, hex ID, DLC, DLC data bytes, then flag ``R`` (normal) or
``T`` (injected). The normal-run file is a text log instead::

    Timestamp: 1479121434.850202        ID: 0350    000    DLC: 8    05 28 84 66 6d 00 00 a2

Both are converted to :class:`sim.frame.Frame`. Since there is no DBC, use
``RuleDetector(profile, ecus={})`` so rules fall back to learned byte ranges.
"""
from __future__ import annotations

import re
from pathlib import Path

from sim.frame import Frame

_TEXT_RE = re.compile(
    r"Timestamp:\s*([\d.]+)\s+ID:\s*([0-9a-fA-F]+)\s+\S+\s+DLC:\s*(\d)\s*((?:[0-9a-fA-F]{2}\s*)*)")


def load_hcrl_csv(path: str | Path, attack: str = "attack") -> list[Frame]:
    """Parse an HCRL attack CSV (flag R/T) into labelled frames."""
    frames = []
    with Path(path).open() as fh:
        for line in fh:
            parts = [p.strip() for p in line.strip().split(",") if p.strip()]
            if len(parts) < 4:
                continue
            dlc = int(parts[2])
            data = bytes(int(b, 16) for b in parts[3:3 + dlc])
            flag = parts[3 + dlc] if len(parts) > 3 + dlc else "R"
            label = 1 if flag.upper() == "T" else 0
            frames.append(Frame(float(parts[0]), int(parts[1], 16), dlc, data, label,
                                attack if label else "normal"))
    return frames


def load_hcrl_normal(path: str | Path) -> list[Frame]:
    """Parse the HCRL ``normal_run_data.txt`` text log (all label 0)."""
    frames = []
    with Path(path).open() as fh:
        for line in fh:
            m = _TEXT_RE.search(line)
            if not m:
                continue
            dlc = int(m.group(3))
            data = bytes.fromhex(m.group(4))[:dlc]
            frames.append(Frame(float(m.group(1)), int(m.group(2), 16), dlc, data))
    return frames
