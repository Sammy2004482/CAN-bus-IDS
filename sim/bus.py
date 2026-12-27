"""Discrete-event model of a CAN bus with priority arbitration.

Nodes hand the bus :class:`TxRequest` objects (a frame that becomes ready to
send at ``ready``). Whenever the bus is idle, the pending frame with the lowest
arbitration ID wins, exactly as bitwise arbitration does on a real bus. Each
node has a small transmit queue; when it is full new frames from that node are
dropped. This is what makes flooding with a high-priority ID starve legitimate
ECUs, and what gives normal traffic realistic small queuing delays.
"""
from __future__ import annotations

import heapq
from collections import Counter
from dataclasses import dataclass, field

from sim.frame import NORMAL, Frame


@dataclass(slots=True)
class TxRequest:
    """A frame a node wants to send once the bus lets it."""

    ready: float
    arb_id: int
    dlc: int
    data: bytes
    source: str
    label: int = 0
    attack: str = NORMAL


def frame_bits(dlc: int) -> int:
    """Approximate on-wire length of a standard (11-bit ID) data frame.

    47 fixed bits (SOF, ID, control, CRC, ACK, EOF, IFS) plus the data field,
    plus half the worst-case number of stuff bits as a typical average.
    """
    worst_stuff = (34 + 8 * dlc - 1) // 4
    return 47 + 8 * dlc + worst_stuff // 2


@dataclass
class BusStats:
    """Counters collected while scheduling a capture."""

    transmitted: int = 0
    dropped: Counter = field(default_factory=Counter)
    busy_time: float = 0.0

    def load(self, duration: float) -> float:
        return self.busy_time / duration if duration > 0 else 0.0


class CanBus:
    """Arbitrates transmit requests into the sequence of frames on the wire."""

    def __init__(self, bitrate: int = 500_000, tx_queue_depth: int = 3):
        self.bitrate = bitrate
        self.tx_queue_depth = tx_queue_depth

    def transmit(self, requests: list[TxRequest]) -> tuple[list[Frame], BusStats]:
        """Return frames in on-wire order, timestamped at end-of-frame."""
        reqs = sorted(requests, key=lambda r: r.ready)
        stats = BusStats()
        pending: list[tuple[int, float, int, TxRequest]] = []
        queued: Counter = Counter()
        out: list[Frame] = []
        now = reqs[0].ready if reqs else 0.0
        i, n = 0, len(reqs)
        bit_time = 1.0 / self.bitrate
        while i < n or pending:
            if not pending and reqs[i].ready > now:
                now = reqs[i].ready
            while i < n and reqs[i].ready <= now:
                req = reqs[i]
                i += 1
                if queued[req.source] >= self.tx_queue_depth:
                    stats.dropped[req.source] += 1
                    continue
                heapq.heappush(pending, (req.arb_id, req.ready, i, req))
                queued[req.source] += 1
            _, _, _, req = heapq.heappop(pending)
            queued[req.source] -= 1
            duration = frame_bits(req.dlc) * bit_time
            now += duration
            stats.busy_time += duration
            out.append(Frame(now, req.arb_id, req.dlc, req.data, req.label, req.attack))
        stats.transmitted = len(out)
        return out, stats
