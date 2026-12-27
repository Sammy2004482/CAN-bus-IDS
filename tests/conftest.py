"""Shared fixtures: small simulated captures reused across tests."""
from __future__ import annotations

import numpy as np
import pytest

from ids.features import extract_features
from ids.ml_models import make_isolation_forest
from ids.profile import TrafficProfile
from sim.bus import CanBus
from sim.traffic_generator import generate_requests
from sim.vehicle import simulate_vehicle

TRAIN_S = 90.0
TOTAL_S = 150.0


@pytest.fixture(scope="session")
def drive():
    """A 150 s drive: trace plus clean transmit requests."""
    trace = simulate_vehicle(TOTAL_S, seed=3)
    return trace, generate_requests(trace, TOTAL_S, seed=3)


@pytest.fixture(scope="session")
def clean_frames(drive):
    frames, _ = CanBus().transmit(list(drive[1]))
    return frames


@pytest.fixture(scope="session")
def train_frames(clean_frames):
    return [f for f in clean_frames if f.timestamp < TRAIN_S]


@pytest.fixture(scope="session")
def holdout_frames(clean_frames):
    return [f for f in clean_frames if f.timestamp >= TRAIN_S]


@pytest.fixture(scope="session")
def profile(train_frames):
    return TrafficProfile.learn(train_frames)


@pytest.fixture(scope="session")
def iforest(train_frames, holdout_frames, profile):
    """Isolation Forest fitted on train, threshold set for ~0.1% holdout FPR."""
    model = make_isolation_forest().fit(extract_features(train_frames, profile))
    scores = model.score(extract_features(holdout_frames, profile))
    model.threshold = float(np.quantile(scores, 0.999))
    model.meta["score_scale"] = float(np.std(scores))
    return model


def run_attack(drive, attack, seed: int = 11):
    """Apply one attack to the clean drive and arbitrate the bus."""
    reqs = attack.apply(list(drive[1]), np.random.default_rng(seed))
    frames, stats = CanBus().transmit(reqs)
    return frames, stats
