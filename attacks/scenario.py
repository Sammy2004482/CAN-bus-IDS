"""Build the full labelled dataset: one continuous drive split into time blocks.

Blocks are laid out back to back on a single timeline so that train,
validation and test data are separated *by time* (no random shuffling of
correlated adjacent frames)::

    train (clean) | val (all attacks) | test_flooding | test_fuzzing |
    test_spoofing | test_replay | test_suppression | test_mixed | test_clean

Each single-attack test block contains several instances of that attack with
randomised intensity and duration; ``test_mixed`` mixes all types.

CLI::

    python -m attacks.scenario --out data/            # full dataset (~30 min)
    python -m attacks.scenario --out data/ --quick    # small, for smoke tests
"""
from __future__ import annotations

import argparse
import bisect
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from attacks.base import Attack
from attacks.flood import FloodAttack
from attacks.fuzz import FuzzAttack
from attacks.replay import ReplayAttack
from attacks.spoof import SpoofAttack
from attacks.suppress import SuppressAttack
from sim.bus import CanBus
from sim.frame import Frame, read_csv, write_csv
from sim.traffic_generator import generate_requests
from sim.vehicle import simulate_vehicle

ATTACK_KINDS = ("flooding", "fuzzing", "spoofing", "replay", "suppression")


@dataclass
class Block:
    """A contiguous slice of the timeline with the attacks it contains."""

    name: str
    start: float
    end: float
    attacks: list[Attack] = field(default_factory=list)


def sample_attack(kind: str, start: float, duration: float, rng: np.random.Generator) -> Attack:
    """Draw one attack instance of ``kind`` with randomised parameters."""
    if kind == "flooding":
        return FloodAttack(start, duration, arb_id=int(rng.choice([0x000, 0x000, 0x001, 0x050])),
                           rate_hz=float(rng.choice([1000.0, 2000.0, 4000.0])))
    if kind == "fuzzing":
        return FuzzAttack(start, duration, rate_hz=float(rng.choice([50.0, 200.0, 500.0])),
                          known_ids_only=bool(rng.random() < 0.25))
    if kind == "spoofing":
        variant = int(rng.integers(0, 5))
        if variant == 0:
            return SpoofAttack(start, duration, 0x0B4, rate_hz=100.0,
                               set_values={"speed_kph": 0.0}, offsets={})
        if variant == 1:
            return SpoofAttack(start, duration, 0x0B4, rate_hz=float(rng.choice([50.0, 200.0])),
                               offsets={"speed_kph": 40.0})
        if variant == 2:
            return SpoofAttack(start, duration, 0x0B4, rate_hz=100.0,
                               set_values={"speed_kph": 280.0}, offsets={})
        if variant == 3:
            return SpoofAttack(start, duration, 0x0A0, rate_hz=200.0,
                               set_values={"rpm": 6500.0}, offsets={})
        return SpoofAttack(start, duration, 0x0C0, rate_hz=100.0,
                           set_values={"brake_bar": 150.0, "brake_on": 1.0}, offsets={})
    if kind == "replay":
        ids = [[0x0B4], [0x0A0, 0x0B4, 0x1A0], None, [0x0C0]][int(rng.integers(0, 4))]
        return ReplayAttack(start, duration, offset_s=float(rng.uniform(10.0, 60.0)), ids=ids)
    if kind == "suppression":
        return SuppressAttack(start, duration,
                              target_id=int(rng.choice([0x0C0, 0x0B4, 0x0D0, 0x2C0])))
    raise ValueError(f"unknown attack kind {kind!r}")


def _place(kinds: list[str], start: float, end: float, rng: np.random.Generator,
           dur_range: tuple[float, float]) -> list[Attack]:
    """Spread one attack per slot across ``[start, end)``, 10 s margin at edges."""
    slot = (end - start - 10.0) / len(kinds)
    attacks = []
    for i, kind in enumerate(kinds):
        dur = float(rng.uniform(*dur_range))
        t0 = start + 10.0 + i * slot + float(rng.uniform(0.0, max(slot - dur - 5.0, 0.0)))
        attacks.append(sample_attack(kind, round(t0, 3), round(dur, 3), rng))
    return attacks


def build_timeline(seed: int = 7, quick: bool = False) -> list[Block]:
    """Lay out the train / validation / test blocks and their attacks."""
    rng = np.random.default_rng(seed)
    scale = 0.25 if quick else 1.0
    per_type = 2 if quick else 4
    dur_range = (2.0, 6.0)
    layout = [("train", 480.0), ("val", 300.0)]
    layout += [(f"test_{k}", 150.0) for k in ATTACK_KINDS]
    layout += [("test_mixed", 240.0), ("test_clean", 180.0)]

    blocks, t = [], 0.0
    for name, length in layout:
        length = round(length * scale, 3)
        block = Block(name, t, t + length)
        if name == "val":
            kinds = list(ATTACK_KINDS) * (1 if quick else 2)
            rng.shuffle(kinds)
            block.attacks = _place(kinds, block.start, block.end, rng, dur_range)
        elif name == "test_mixed":
            kinds = list(rng.choice(ATTACK_KINDS, size=4 if quick else 8))
            block.attacks = _place(kinds, block.start, block.end, rng, dur_range)
        elif name.startswith("test_") and name[5:] in ATTACK_KINDS:
            block.attacks = _place([name[5:]] * per_type, block.start, block.end, rng, dur_range)
        blocks.append(block)
        t += length
    return blocks


def build_frames(blocks: list[Block], seed: int = 7) -> tuple[list[Frame], dict]:
    """Simulate the whole timeline, apply every attack and arbitrate the bus."""
    duration = blocks[-1].end
    trace = simulate_vehicle(duration, seed=seed)
    requests = generate_requests(trace, duration, seed)
    rng = np.random.default_rng(seed + 2)
    for block in blocks:
        for attack in block.attacks:
            requests = attack.apply(requests, rng)
    frames, stats = CanBus().transmit(requests)
    info = {"bus_load": stats.load(duration), "dropped": dict(stats.dropped),
            "frames": len(frames), "duration": duration}
    return frames, info


def save_dataset(out_dir: str | Path, seed: int = 7, quick: bool = False) -> Path:
    """Generate and write ``frames.csv`` plus ``scenario.json`` metadata."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    blocks = build_timeline(seed, quick)
    frames, info = build_frames(blocks, seed)
    write_csv(frames, out / "frames.csv")
    meta = {
        "seed": seed,
        "quick": quick,
        "bus": info,
        "blocks": [
            {"name": b.name, "start": b.start, "end": b.end,
             "attacks": [a.describe() for a in b.attacks]}
            for b in blocks
        ],
    }
    (out / "scenario.json").write_text(json.dumps(meta, indent=2))
    return out


def load_dataset(data_dir: str | Path) -> tuple[list[Frame], dict]:
    """Load frames and scenario metadata written by :func:`save_dataset`."""
    data_dir = Path(data_dir)
    return read_csv(data_dir / "frames.csv"), json.loads((data_dir / "scenario.json").read_text())


def slice_frames(frames: list[Frame], start: float, end: float) -> list[Frame]:
    """Frames with ``start <= timestamp < end`` (frames are time ordered)."""
    times = [f.timestamp for f in frames]
    return frames[bisect.bisect_left(times, start):bisect.bisect_left(times, end)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the labelled CAN IDS dataset")
    parser.add_argument("--out", default="data")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--quick", action="store_true", help="quarter-length timeline")
    args = parser.parse_args()
    out = save_dataset(args.out, args.seed, args.quick)
    meta = json.loads((out / "scenario.json").read_text())
    print(f"wrote {meta['bus']['frames']} frames over {meta['bus']['duration']:.0f} s "
          f"(bus load {meta['bus']['bus_load']:.1%})")
    for b in meta["blocks"]:
        print(f"  {b['name']:<18} {b['start']:7.1f}-{b['end']:7.1f} s  {len(b['attacks'])} attacks")


if __name__ == "__main__":
    main()
