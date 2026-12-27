"""Detection layers: profile, rules, timing, features, ML models."""
from __future__ import annotations

import numpy as np
import pytest

from attacks.flood import FloodAttack
from attacks.fuzz import FuzzAttack
from attacks.replay import ReplayAttack
from attacks.spoof import SpoofAttack
from attacks.suppress import SuppressAttack
from ids.features import FEATURE_NAMES, FeatureExtractor, extract_features
from ids.ml_models import (CompiledIsolationForest, make_isolation_forest, make_one_class_svm,
                           make_random_forest, tune_threshold)
from ids.profile import TrafficProfile
from ids.rules import RuleDetector
from ids.timing import TimingDetector
from sim.ecus import ECU_BY_ID
from sim.frame import Frame
from tests.conftest import run_attack


@pytest.mark.req("REQ-9")
def test_req9_profile_rejects_attack_frames(train_frames):
    tainted = list(train_frames[:1000]) + [Frame(1.0, 0x000, 8, bytes(8), 1, "flooding")]
    with pytest.raises(ValueError):
        TrafficProfile.learn(tainted)


@pytest.mark.req("REQ-9")
def test_req9_unsupervised_models_reject_labelled_attacks():
    X = np.random.default_rng(0).normal(size=(200, len(FEATURE_NAMES)))
    y = np.zeros(200)
    y[5] = 1
    for model in (make_isolation_forest(), make_one_class_svm()):
        with pytest.raises(ValueError):
            model.fit(X, y)
    with pytest.raises(ValueError):
        make_random_forest().fit(X)  # supervised needs labels


def test_profile_learns_periods(profile):
    assert set(profile.ids) == set(ECU_BY_ID)
    for arb_id, st in profile.ids.items():
        assert st.period == pytest.approx(ECU_BY_ID[arb_id].period, rel=0.01)
        assert st.dlc == ECU_BY_ID[arb_id].dlc


def test_profile_save_load(profile, tmp_path):
    profile.save(tmp_path / "p.json")
    loaded = TrafficProfile.load(tmp_path / "p.json")
    assert loaded.ids == profile.ids


@pytest.mark.req("REQ-6")
def test_req6_no_false_positives_on_clean_holdout(profile, holdout_frames):
    rules, timing = RuleDetector(profile), TimingDetector(profile)
    flagged_rules = sum(rules.check(f).flagged for f in holdout_frames)
    flagged_timing = 0
    missing = []
    for f in holdout_frames:
        flagged_timing += timing.check(f).flagged
        missing += timing.check_missing(f.timestamp)
    assert flagged_rules / len(holdout_frames) < 1e-3
    assert flagged_timing / len(holdout_frames) < 1e-3
    assert not missing


@pytest.mark.parametrize("frame,reason", [
    (Frame(0, 0x123, 8, bytes(8)), "unknown_id"),
    (Frame(0, 0x0B4, 4, bytes(4)), "dlc_mismatch"),
    (Frame(0, 0x0B4, 8, bytes(8)), "checksum"),
])
def test_rules_flag_malformed(profile, frame, reason):
    verdict = RuleDetector(profile).check(frame)
    assert verdict.flagged and reason in verdict.reasons


def test_rules_signal_range_and_consistency(profile):
    rules = RuleDetector(profile)
    wheels = ECU_BY_ID[0x1A0].encode({k: 50.0 for k in ("wheel_fl", "wheel_fr", "wheel_rl", "wheel_rr")})
    assert not rules.check(Frame(1.00, 0x1A0, 8, wheels)).flagged
    speed = ECU_BY_ID[0x0B4]
    ok = rules.check(Frame(1.01, 0x0B4, 8, speed.encode({"speed_kph": 51.0}, 1)))
    assert not ok.flagged
    fake = rules.check(Frame(1.02, 0x0B4, 8, speed.encode({"speed_kph": 90.0}, 2)))
    assert fake.flagged and "consistency" in fake.reasons
    over = rules.check(Frame(1.03, 0x0B4, 8, speed.encode({"speed_kph": 300.0}, 3)))
    assert "signal_range" in over.reasons


def test_rules_without_dbc_use_learned_byte_ranges(profile):
    rules = RuleDetector(profile, ecus={})
    frame = Frame(0, 0x2C0, 4, bytes([250, 250, 250, 0]))  # temps far above learned range
    verdict = rules.check(frame)
    assert verdict.flagged and verdict.reasons == ("byte_range",)


def test_timing_flags_injected_not_genuine(profile):
    timing = TimingDetector(profile)
    t = 0.0
    flags = []
    for k in range(20):  # genuine 0x0B4 every 20 ms, attacker between them
        flags.append(("g", timing.check(Frame(t + 0.020 * k, 0x0B4, 8, bytes(8))).flagged))
        flags.append(("a", timing.check(Frame(t + 0.020 * k + 0.007, 0x0B4, 8, bytes(8))).flagged))
    assert all(f for who, f in flags if who == "a")
    assert not any(f for who, f in flags if who == "g")


def test_timing_missing_event(profile):
    timing = TimingDetector(profile)
    for k in range(10):
        timing.check(Frame(0.02 * k, 0x0C0, 4, bytes(4)))
    assert not timing.check_missing(0.2)
    events = timing.check_missing(0.18 + 0.1)
    assert [e.arb_id for e in events] == [0x0C0]
    assert not timing.check_missing(0.5)  # reported once per silence


def test_features_shape_and_values(profile, holdout_frames):
    X = extract_features(holdout_frames[:3000], profile)
    assert X.shape == (3000, len(FEATURE_NAMES))
    assert np.isfinite(X).all()
    col = {n: i for i, n in enumerate(FEATURE_NAMES)}
    assert np.median(X[1000:, col["win_rate_ratio"]]) == pytest.approx(1.0, abs=0.1)
    assert np.median(np.abs(X[1000:, col["dt_id_log_ratio"]])) < 0.05
    fx = FeatureExtractor(profile)
    vec = fx.update(Frame(0.0, 0x7FF, 8, bytes(range(8))))
    assert vec[col["payload_entropy"]] == pytest.approx(3.0)  # 8 distinct bytes
    assert vec[col["dlc_dev"]] > 0  # unknown ID


def test_compiled_iforest_matches_sklearn():
    rng = np.random.default_rng(1)
    model = make_isolation_forest().fit(rng.normal(size=(5000, 6)))
    X = rng.normal(size=(2000, 6)) * 3
    fast = CompiledIsolationForest(model.estimator[-1])
    pre = model.estimator[:-1].transform(X)
    np.testing.assert_allclose(fast.score_samples(pre), model.estimator[-1].score_samples(pre),
                               rtol=1e-12, atol=1e-12)


def test_tune_threshold_respects_fpr():
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(10_000), np.ones(500)].astype(bool)
    s = np.r_[rng.normal(0, 1, 10_000), rng.normal(3, 1, 500)]
    thr = tune_threshold(s, y, max_fpr=0.01)
    assert np.mean(s[~y] >= thr) <= 0.01
    assert np.mean(s[y] >= thr) > 0.5


def test_iforest_scores_attacks_higher(drive, profile, iforest):
    frames, _ = run_attack(drive, FuzzAttack(100.0, 3.0))
    X = extract_features(frames, profile)
    y = np.array([f.label for f in frames], bool)
    s = iforest.score(X)
    assert s[y].mean() > s[~y].mean()
    assert np.mean(s[y] >= iforest.threshold) > 0.3


# -- detection latency requirements on a small scenario -------------------
def _first_alert_latency(drive, profile, iforest, attack):
    from ids.stream_detector import StreamDetector
    frames, _ = run_attack(drive, attack)
    frames = [f for f in frames if f.timestamp >= attack.start - 5.0]
    det = StreamDetector(profile, {"iforest": iforest})
    alerts = [a for a in det.run_frames(frames) if attack.start <= a.timestamp <= attack.end + 1.0]
    assert alerts, f"{attack.kind} not detected"
    return min(a.timestamp for a in alerts) - attack.start


@pytest.mark.req("REQ-1")
def test_req1_flood_detected_within_100ms(drive, profile, iforest):
    assert _first_alert_latency(drive, profile, iforest, FloodAttack(100.0, 3.0)) <= 0.100


@pytest.mark.req("REQ-2")
def test_req2_fuzz_detected_within_100ms(drive, profile, iforest):
    assert _first_alert_latency(drive, profile, iforest, FuzzAttack(100.0, 3.0, rate_hz=50)) <= 0.100


@pytest.mark.req("REQ-3")
@pytest.mark.parametrize("target,values", [(0x0B4, {"speed_kph": 0.0}), (0x0A0, {"rpm": 6500.0}),
                                           (0x0C0, {"brake_bar": 150.0, "brake_on": 1.0})])
def test_req3_spoof_detected_within_200ms(drive, profile, iforest, target, values):
    attack = SpoofAttack(100.0, 3.0, target, rate_hz=100, set_values=values, offsets={})
    assert _first_alert_latency(drive, profile, iforest, attack) <= 0.200


@pytest.mark.req("REQ-4")
def test_req4_replay_detected_within_500ms(drive, profile, iforest):
    attack = ReplayAttack(100.0, 3.0, offset_s=40.0, ids=[0x0B4])
    assert _first_alert_latency(drive, profile, iforest, attack) <= 0.500


@pytest.mark.req("REQ-5")
@pytest.mark.parametrize("target", [0x0C0, 0x0D0, 0x2C0])
def test_req5_suppression_detected_within_5_periods(drive, profile, iforest, target):
    latency = _first_alert_latency(drive, profile, iforest, SuppressAttack(100.0, 3.0, target))
    assert latency <= max(5 * ECU_BY_ID[target].period, 0.1)
