"""Live streaming demo on python-can's in-process ``virtual`` bus.

Plays a slice of the labelled capture (by default the mixed-attack block) onto
a virtual CAN channel in real time while :class:`ids.stream_detector.StreamDetector`
listens on the same channel and prints alerts as they happen. Works without
Linux vcan; on Linux you can instead run ``sim.bus_player`` and
``ids.stream_detector`` in two terminals against ``vcan0``.

Usage (after ``python -m eval.evaluate`` has produced models)::

    python scripts/live_demo.py --seconds 30
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import can  # noqa: E402

from attacks.scenario import load_dataset, slice_frames  # noqa: E402
from ids.alerts import JsonlAlertSink  # noqa: E402
from ids.stream_detector import load_detector  # noqa: E402
from sim.bus_player import play  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default="data")
    parser.add_argument("--artifacts", default="results/models")
    parser.add_argument("--block", default="test_mixed")
    parser.add_argument("--offset", type=float, default=None,
                        help="seconds into the block to start (default: 3 s before 1st attack)")
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--alerts", default="results/live_alerts.jsonl")
    args = parser.parse_args()

    frames, meta = load_dataset(args.data)
    block = next(b for b in meta["blocks"] if b["name"] == args.block)
    if args.offset is None:
        start = (block["attacks"][0]["start"] - 3.0) if block["attacks"] else block["start"]
    else:
        start = block["start"] + args.offset
    chunk = slice_frames(frames, start, start + args.seconds)
    attacks = [a for a in block["attacks"] if a["start"] < start + args.seconds and a["end"] > start]
    print(f"playing {len(chunk)} frames ({args.seconds:.0f} s from t={start:.1f}); "
          f"ground truth: " + json.dumps([(a["kind"], round(a["start"] - start, 2)) for a in attacks]))

    sink = JsonlAlertSink(args.alerts)
    det = load_detector(args.artifacts, ["iforest"], sink=sink)
    channel = "ids-demo"
    t_start = time.time()  # reset when playback starts

    def show(alert):
        print(f"  +{alert.timestamp - t_start:6.2f}s ALERT {alert.detector:<7} "
              f"{alert.attack_type:<11} id=0x{alert.arb_id:03X} conf={alert.confidence:.2f} reasons={','.join(alert.reasons)}")

    with can.Bus(interface="virtual", channel=channel, preserve_timestamps=True) as tx, \
            can.Bus(interface="virtual", channel=channel) as rx:
        t_start = time.time()
        player = threading.Thread(target=play, args=(chunk, tx), daemon=True)
        player.start()
        det.run_bus(rx, duration=args.seconds + 1.0, on_alert=show)
        player.join(timeout=2.0)
    sink.close()
    print(f"processed {det.frames_processed} frames live, {len(det.alerts.alerts)} alerts "
          f"-> {args.alerts}")


if __name__ == "__main__":
    main()
