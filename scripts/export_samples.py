"""Export small labelled CSV excerpts (one per attack type) into data/samples/.

The full dataset (~40 MB) is regenerated with ``python -m attacks.scenario``
and not committed; these excerpts show what each attack looks like on the bus.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from attacks.scenario import ATTACK_KINDS, load_dataset, slice_frames  # noqa: E402
from sim.frame import write_csv  # noqa: E402


def main(data_dir: str = "data", before: float = 0.5, after: float = 1.0) -> None:
    frames, meta = load_dataset(data_dir)
    out = Path(data_dir) / "samples"
    train = meta["blocks"][0]
    write_csv(slice_frames(frames, train["start"] + 10.0, train["start"] + 11.0), out / "normal.csv")
    for kind in ATTACK_KINDS:
        block = next(b for b in meta["blocks"] if b["name"] == f"test_{kind}")
        atk = block["attacks"][0]
        chunk = slice_frames(frames, atk["start"] - before, atk["start"] + after)
        write_csv(chunk, out / f"{kind}.csv")
        print(f"{kind:<12} {len(chunk):6d} frames, {sum(f.label for f in chunk)} attack")


if __name__ == "__main__":
    main(*sys.argv[1:2])
