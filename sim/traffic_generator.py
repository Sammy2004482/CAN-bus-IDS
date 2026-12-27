"""Generate clean, labelled CAN traffic from the vehicle model and ECU specs.

Each ECU sends its message at its nominal period with a per-ECU random phase,
a small clock drift (tens of ppm) and Gaussian jitter. Payloads are encoded
from the vehicle trace at the moment the frame becomes ready. The resulting
transmit requests go through :class:`sim.bus.CanBus` for arbitration.

CLI::

    python -m sim.traffic_generator --duration 300 --out data/normal.csv
"""
from __future__ import annotations

import argparse

import numpy as np

from sim.bus import CanBus, TxRequest
from sim.ecus import ECUS, EcuSpec
from sim.frame import Frame, write_csv
from sim.vehicle import VehicleTrace, simulate_vehicle


def ecu_requests(ecu: EcuSpec, trace: VehicleTrace, t_end: float,
                 rng: np.random.Generator) -> list[TxRequest]:
    """All transmit requests one ECU makes during ``[0, t_end)``."""
    phase = rng.uniform(0.0, ecu.period)
    drift = 1.0 + rng.normal(0.0, 30e-6)
    n = int((t_end - phase) / (ecu.period * drift)) + 1
    nominal = phase + np.arange(n) * ecu.period * drift
    times = nominal + rng.normal(0.0, ecu.jitter * ecu.period, size=n)
    times = np.maximum.accumulate(np.maximum(times, 0.0))
    reqs = []
    for k, t in enumerate(times):
        if t >= t_end:
            break
        data = ecu.encode(trace.sample(t), counter=k)
        reqs.append(TxRequest(float(t), ecu.arb_id, ecu.dlc, data, ecu.name))
    return reqs


def generate_requests(trace: VehicleTrace, duration: float, seed: int = 0,
                      ecus: tuple[EcuSpec, ...] = ECUS) -> list[TxRequest]:
    """Transmit requests from every ECU, sorted by ready time."""
    rng = np.random.default_rng(seed + 1)
    reqs: list[TxRequest] = []
    for ecu in ecus:
        reqs.extend(ecu_requests(ecu, trace, duration, rng))
    reqs.sort(key=lambda r: r.ready)
    return reqs


def generate_normal_traffic(duration: float, seed: int = 0) -> list[Frame]:
    """Simulate ``duration`` seconds of attack-free bus traffic."""
    trace = simulate_vehicle(duration, seed=seed)
    frames, _ = CanBus().transmit(generate_requests(trace, duration, seed))
    return frames


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--duration", type=float, default=300.0, help="seconds")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="data/normal.csv")
    args = parser.parse_args()
    frames = generate_normal_traffic(args.duration, args.seed)
    write_csv(frames, args.out)
    print(f"wrote {len(frames)} frames ({len(frames) / args.duration:.0f} fps) to {args.out}")


if __name__ == "__main__":
    main()
