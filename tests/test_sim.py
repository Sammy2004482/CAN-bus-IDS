"""Traffic simulator: ECU encoding, timing, determinism, bus arbitration."""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pytest

from sim.bus import CanBus, TxRequest, frame_bits
from sim.ecus import ECU_BY_ID, ECUS
from sim.frame import Frame, read_csv, write_csv
from sim.traffic_generator import generate_normal_traffic


def test_ecu_count_and_unique_ids():
    assert 6 <= len(ECUS) <= 10
    assert len({e.arb_id for e in ECUS}) == len(ECUS)
    assert all(0 <= e.arb_id < 0x800 and 0 <= e.dlc <= 8 for e in ECUS)


def test_encode_decode_roundtrip():
    speed = ECU_BY_ID[0x0B4]
    data = speed.encode({"speed_kph": 87.65}, counter=5)
    assert len(data) == speed.dlc
    assert speed.decode(data)["speed_kph"] == pytest.approx(87.65, abs=0.01)
    assert speed.counter(data) == 5
    assert data[speed.checksum_byte] == speed.checksum(data)
    steer = ECU_BY_ID[0x0D0]
    assert steer.decode(steer.encode({"steer_deg": -123.4, "steer_rate": -50}))["steer_deg"] == \
        pytest.approx(-123.4, abs=0.05)


def test_reserved_bytes_are_zero(clean_frames):
    for f in clean_frames[:5000]:
        ecu = ECU_BY_ID[f.arb_id]
        assert all(f.data[i] == 0 for i in ecu.reserved_bytes())


@pytest.mark.req("REQ-12")
def test_req12_periods_match_spec(clean_frames):
    times = defaultdict(list)
    for f in clean_frames:
        times[f.arb_id].append(f.timestamp)
    for arb_id, ts in times.items():
        period = ECU_BY_ID[arb_id].period
        dt = np.diff(ts)
        assert np.median(dt) == pytest.approx(period, rel=0.01)
        assert dt.std() < 0.1 * period  # small jitter, no gaps on a clean bus


def test_signals_are_smooth(drive):
    trace = drive[0]
    speed = trace.signals["speed_kph"]
    accel = np.diff(speed) / 3.6 / trace.dt
    assert np.abs(accel).max() < 6.0  # m/s^2: physically plausible
    assert speed.max() > 30  # the drive actually moves
    rpm = trace.signals["rpm"]
    moving = speed > 5
    assert np.corrcoef(speed[moving], rpm[moving])[0, 1] > 0.3  # RPM follows speed


@pytest.mark.req("REQ-13")
def test_req13_deterministic_given_seed():
    a = generate_normal_traffic(5.0, seed=42)
    b = generate_normal_traffic(5.0, seed=42)
    c = generate_normal_traffic(5.0, seed=43)
    assert [(f.timestamp, f.arb_id, f.data) for f in a] == [(f.timestamp, f.arb_id, f.data) for f in b]
    assert [f.data for f in a] != [f.data for f in c]


@pytest.mark.req("REQ-14")
def test_req14_csv_log_fields_roundtrip(tmp_path):
    frames = [Frame(1.000123, 0x0B4, 8, bytes(range(8)), 0, "normal"),
              Frame(1.5, 0x000, 0, b"", 1, "flooding")]
    path = tmp_path / "log.csv"
    write_csv(frames, path)
    header = path.read_text().splitlines()[0]
    assert header == "timestamp,arb_id,dlc,data,label,attack"
    assert read_csv(path) == frames


def test_arbitration_lowest_id_wins():
    reqs = [TxRequest(0.0, 0x300, 8, bytes(8), "a"), TxRequest(0.0, 0x100, 8, bytes(8), "b"),
            TxRequest(0.0, 0x200, 8, bytes(8), "c")]
    frames, _ = CanBus().transmit(reqs)
    assert [f.arb_id for f in frames] == [0x100, 0x200, 0x300]
    # Back-to-back: each frame ends one frame-time after the previous.
    t_frame = frame_bits(8) / 500_000
    assert np.diff([f.timestamp for f in frames]) == pytest.approx([t_frame, t_frame])


def test_normal_bus_load_is_realistic(clean_frames):
    fps = len(clean_frames) / (clean_frames[-1].timestamp - clean_frames[0].timestamp)
    assert 350 < fps < 450
