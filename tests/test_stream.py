"""Streaming mode on a python-can virtual bus, alert format, and data loaders."""
from __future__ import annotations

import json
import threading
import time

import can
import pytest

from attacks.flood import FloodAttack
from data.loaders import load_hcrl_csv, load_hcrl_normal
from eval.benchmark import run_benchmarks
from ids.alerts import AlertManager, JsonlAlertSink
from ids.stream_detector import StreamDetector
from sim.bus_player import play
from tests.conftest import run_attack


@pytest.mark.req("REQ-10")
def test_req10_live_stream_detects_flood(drive, profile, iforest, tmp_path):
    frames, _ = run_attack(drive, FloodAttack(100.0, 1.0, rate_hz=1000))
    chunk = [f for f in frames if 99.0 <= f.timestamp < 101.5]
    sink = JsonlAlertSink(tmp_path / "alerts.jsonl")
    det = StreamDetector(profile, {"iforest": iforest}, sink=sink)
    with can.Bus(interface="virtual", channel="t-live", preserve_timestamps=True) as tx, \
            can.Bus(interface="virtual", channel="t-live") as rx:
        t0 = time.time()
        player = threading.Thread(target=play, args=(chunk, tx), daemon=True)
        player.start()
        det.run_bus(rx, duration=3.5)
        player.join(timeout=2)
    sink.close()
    assert det.frames_processed == len(chunk)
    flood_alerts = [a for a in det.alerts.alerts if a.attack_type == "flooding"]
    assert flood_alerts
    # Attack starts 1 s into playback; first flooding alert should follow promptly.
    assert flood_alerts[0].timestamp - (t0 + 1.0) < 0.15
    lines = (tmp_path / "alerts.jsonl").read_text().splitlines()
    assert len(lines) == len(det.alerts.alerts)


@pytest.mark.req("REQ-8")
def test_req8_alert_has_required_fields(tmp_path):
    sink = JsonlAlertSink(tmp_path / "a.jsonl")
    mgr = AlertManager(cooldown=1.0, sink=sink)
    assert mgr.observe("rules", "fuzzing", 0x7AB, 10.0, 9.99, 1.0, ("unknown_id",))
    assert mgr.observe("rules", "fuzzing", 0x7AC, 10.5, 10.5, 1.0, ("unknown_id",)) is None  # same episode
    assert mgr.observe("rules", "fuzzing", 0x7AD, 12.0, 12.0, 1.0, ("unknown_id",))  # new episode
    sink.close()
    rec = json.loads((tmp_path / "a.jsonl").read_text().splitlines()[0])
    for key in ("timestamp", "attack_type", "arb_id", "confidence", "detector"):
        assert key in rec
    assert rec["arb_id"] == "0x7AB" and 0 <= rec["confidence"] <= 1


@pytest.mark.req("REQ-7")
def test_req7_throughput(profile, iforest, holdout_frames):
    perf = run_benchmarks(holdout_frames[:20_000], profile, {"iforest": iforest})
    assert perf["pipeline_rules+timing"]["fps"] >= 20_000
    assert perf["pipeline_rules+timing+iforest"]["fps"] >= 4_000


def test_offline_deferred_matches_live_scoring(clean_frames, profile, iforest):
    chunk = clean_frames[:8000]
    live = StreamDetector(profile, {"iforest": iforest}, record=True)
    live.run_frames(chunk)
    batch = StreamDetector(profile, {"iforest": iforest}, record=True, defer_ml=True)
    batch.run_frames(chunk)
    assert live.records["iforest"].scores == pytest.approx(batch.records["iforest"].scores)
    assert [(a.timestamp, a.detector) for a in live.alerts.alerts] == \
        [(a.timestamp, a.detector) for a in batch.alerts.alerts]


def test_hcrl_loaders(tmp_path):
    attack = tmp_path / "DoS.csv"
    attack.write_text("1478198376.389427,0316,8,05,21,68,09,21,21,00,6f,R\n"
                      "1478198376.389636,0000,8,00,00,00,00,00,00,00,00,T\n"
                      "1478198376.390000,0080,2,01,02,R\n")
    frames = load_hcrl_csv(attack, "flooding")
    assert [(f.arb_id, f.dlc, f.label) for f in frames] == [(0x316, 8, 0), (0x000, 8, 1), (0x080, 2, 0)]
    assert frames[1].attack == "flooding" and frames[2].data == b"\x01\x02"
    normal = tmp_path / "normal.txt"
    normal.write_text("Timestamp: 1479121434.850202        ID: 0350    000    DLC: 8    "
                      "05 28 84 66 6d 00 00 a2\n")
    (f,) = load_hcrl_normal(normal)
    assert f.arb_id == 0x350 and f.data == bytes.fromhex("052884666d0000a2")
