"""Attack injectors: correct labels, configurable intensity, bus effects."""
from __future__ import annotations

import numpy as np
import pytest

from attacks.flood import FloodAttack
from attacks.fuzz import FuzzAttack
from attacks.replay import ReplayAttack
from attacks.scenario import build_timeline
from attacks.spoof import SpoofAttack
from attacks.suppress import SuppressAttack
from sim.ecus import ECU_BY_ID
from tests.conftest import run_attack

START, DUR = 100.0, 3.0


def _in_window(frames, lo=START, hi=START + DUR + 0.5):
    return [f for f in frames if lo <= f.timestamp < hi]


@pytest.mark.req("REQ-15")
def test_req15_every_attack_frame_labelled(drive):
    for attack in (FloodAttack(START, DUR), FuzzAttack(START, DUR), SpoofAttack(START, DUR),
                   ReplayAttack(START, DUR)):
        frames, _ = run_attack(drive, attack)
        bad = [f for f in frames if f.label == 1]
        assert bad, attack.kind
        assert all(f.attack == attack.kind for f in bad)
        assert all(START <= f.timestamp <= START + DUR + 0.5 for f in bad)
        assert all(f.attack == "normal" for f in frames if f.label == 0)


def test_flood_starves_legitimate_traffic(drive):
    frames, stats = run_attack(drive, FloodAttack(START, DUR, rate_hz=5000))  # above bus capacity
    win = _in_window(frames, START + 0.5, START + DUR)
    legit = [f for f in win if f.label == 0]
    assert len(legit) < 0.1 * 400 * (DUR - 0.5)  # nearly all genuine frames starved
    assert sum(stats.dropped.values()) > 0


def test_flood_rate_is_configurable(drive):
    low, _ = run_attack(drive, FloodAttack(START, DUR, rate_hz=500))
    high, _ = run_attack(drive, FloodAttack(START, DUR, rate_hz=2000))
    n_low = sum(f.label for f in low)
    n_high = sum(f.label for f in high)
    assert n_low == pytest.approx(500 * DUR, rel=0.05)
    assert n_high == pytest.approx(2000 * DUR, rel=0.05)


def test_fuzz_random_ids_and_dlcs(drive):
    frames, _ = run_attack(drive, FuzzAttack(START, DUR, rate_hz=300))
    bad = [f for f in frames if f.label]
    assert len({f.arb_id for f in bad}) > 100
    assert len({f.dlc for f in bad}) > 5


def test_spoof_is_well_formed_but_false(drive):
    frames, _ = run_attack(drive, SpoofAttack(START, DUR, 0x0B4, rate_hz=100,
                                              set_values={"speed_kph": 0.0}, offsets={}))
    ecu = ECU_BY_ID[0x0B4]
    bad = [f for f in frames if f.label]
    assert len(bad) == pytest.approx(100 * DUR, rel=0.05)
    for f in bad:
        assert f.arb_id == 0x0B4 and f.dlc == ecu.dlc
        assert f.data[ecu.checksum_byte] == ecu.checksum(f.data)  # attacker knows the E2E scheme
        assert ecu.decode(f.data)["speed_kph"] == 0.0


def test_replay_resends_old_payloads(drive):
    frames, _ = run_attack(drive, ReplayAttack(START, DUR, offset_s=30.0, ids=[0x0B4]))
    old = {f.data for f in frames if f.arb_id == 0x0B4 and START - 30 <= f.timestamp < START - 30 + DUR + 0.1}
    bad = [f for f in frames if f.label]
    assert bad and all(f.arb_id == 0x0B4 for f in bad)
    assert all(f.data in old for f in bad)


def test_suppression_removes_target(drive):
    frames, _ = run_attack(drive, SuppressAttack(START, DUR, target_id=0x0C0))
    assert not [f for f in frames if f.arb_id == 0x0C0 and START + 0.01 < f.timestamp < START + DUR]
    assert [f for f in frames if f.arb_id == 0x0C0 and f.timestamp > START + DUR + 0.1]


@pytest.mark.req("REQ-11")
def test_req11_timeline_is_split_by_time():
    blocks = build_timeline(seed=1, quick=True)
    assert blocks[0].name == "train" and not blocks[0].attacks
    assert blocks[1].name == "val"
    for a, b in zip(blocks, blocks[1:]):
        assert a.end == b.start
    for block in blocks:
        for atk in block.attacks:
            assert block.start < atk.start and atk.end < block.end
    kinds = {a.kind for b in blocks if b.name.startswith("test_") for a in b.attacks}
    assert kinds == {"flooding", "fuzzing", "spoofing", "replay", "suppression"}
    mixed = next(b for b in blocks if b.name == "test_mixed")
    assert len(mixed.attacks) >= 2
    assert np.all(np.diff([a.start for a in mixed.attacks]) > 0)
