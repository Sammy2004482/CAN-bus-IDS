"""Play a labelled capture onto a real or virtual python-can bus in real time.

Frames keep their relative timing (``speed`` > 1 plays faster). By default the
original simulated timestamps are carried on the messages (shifted to "now"),
like hardware timestamps on SocketCAN, so timing detection is not distorted by
Python's sleep jitter on the sending side.

CLI::

    python -m sim.bus_player data/frames.csv --interface socketcan --channel vcan0
"""
from __future__ import annotations

import argparse
import time

import can

from sim.frame import Frame, read_csv


def play(frames: list[Frame], bus: can.BusABC, speed: float = 1.0,
         keep_timestamps: bool = True, stop=None) -> int:
    """Send ``frames`` on ``bus`` paced by their timestamps; returns count sent."""
    if not frames:
        return 0
    t0_log = frames[0].timestamp
    t0_wall = time.time()
    sent = 0
    for frame in frames:
        if stop is not None and stop.is_set():
            break
        due = t0_wall + (frame.timestamp - t0_log) / speed
        delay = due - time.time()
        if delay > 0.001:
            time.sleep(delay)
        msg = can.Message(arbitration_id=frame.arb_id, data=frame.data, dlc=frame.dlc,
                          is_extended_id=False,
                          timestamp=(t0_wall + frame.timestamp - t0_log) if keep_timestamps else 0.0)
        bus.send(msg)
        sent += 1
    return sent


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay a CSV capture onto a CAN bus")
    parser.add_argument("csv")
    parser.add_argument("--interface", default="socketcan")
    parser.add_argument("--channel", default="vcan0")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--start", type=float, default=None, help="log time to start at")
    parser.add_argument("--end", type=float, default=None, help="log time to stop at")
    args = parser.parse_args()
    frames = [f for f in read_csv(args.csv)
              if (args.start is None or f.timestamp >= args.start)
              and (args.end is None or f.timestamp < args.end)]
    with can.Bus(interface=args.interface, channel=args.channel) as bus:
        print(f"sent {play(frames, bus, args.speed)} frames")


if __name__ == "__main__":
    main()
