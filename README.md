# CAN Bus Intrusion Detection System

A simulated in-vehicle CAN network, a controlled attack injector, and a layered
intrusion detection system (rules, timing, machine learning) that flags attacks
in near real time. It also has a streaming mode that runs on live python-can
bus. Everything runs in software; no vehicle is involved.

**Headline results** (held-out test timeline, 552k frames, split by time; full
tables in [docs/results.md](docs/results.md)):

| | flooding | fuzzing | spoofing | replay | suppression |
|---|---|---|---|---|---|
| Ensemble: attack instances detected | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 |
| Ensemble: median / worst latency | 0 / 0 ms | 0 / 0 ms | 0 / 1 ms | 4 / 5 ms | 48 / 189 ms |
| Frame F1: rules · timing · IsolationForest | 1.00 · 1.00 · 1.00 | 1.00 · 0.01 · 0.67 | 0.66 · 0.69 · 0.99 | 0.03 · 0.72 · 0.42 | event-level only |

On clean held-out traffic there were **0 false alarms**. The full pipeline runs
at **~9,900 frames/s** on one core, about 2.4× the maximum frame rate of a
500 kbit/s bus. All 16 requirements pass; see
[docs/test_report.md](docs/test_report.md).

![Mixed-attack timeline](docs/figures/timeline_mixed.png)

## Why

Classical CAN has no authentication: any node can send any ID. Traffic, though,
is highly regular. Each ECU sends fixed IDs at fixed periods, with payloads in
predictable ranges. An IDS exploits that regularity. See
[docs/threat_model.md](docs/threat_model.md) for the STRIDE analysis and how
SecOC would change the picture.

## Architecture

```
            sim/                          attacks/                     sim/bus.py
 ┌──────────────────────────┐    ┌──────────────────────────┐    ┌─────────────────────┐
 │ vehicle.py  physics trace│    │ flood  fuzz  spoof       │    │ priority arbitration│
 │ ecus.py     "DBC": 9 ECUs├───►│ replay suppress          ├───►│ 500 kbit/s, per-node│──► labelled frames
 │ traffic_generator.py     │    │ (add/remove tx requests, │    │ TX queues, drops    │    (CSV / live bus)
 │   jitter, drift, counters│    │  label = 1 per frame)    │    └─────────────────────┘
 └──────────────────────────┘    └──────────────────────────┘
                                                                              │
     ids/stream_detector.py  (same code offline and live)                     ▼
 ┌──────────────────────────────────────────────────────────────────────────────────┐
 │ per frame ─► rules.py   whitelist · DLC · checksum · reserved bits · DBC ranges  │
 │          │              · speed-vs-wheel consistency                              │
 │          ├─► timing.py  too-early vs last accepted frame · too-fast unknown ID    │
 │          │              · missing-message events                                  │
 │          └─► features.py (12 online features) ─► 50 ms window ─► ml_models.py     │
 │                         IsolationForest (compiled) · One-Class SVM · RandomForest │
 │   classify.py  reasons + context ─► attack type    alerts.py  episodes ─► JSONL   │
 └──────────────────────────────────────────────────────────────────────────────────┘
                                   │
               eval/  metrics · evaluate · benchmark · plots · requirements
```

* **Simulator.** Nine ECUs at 10/20/50/100 ms periods (~400 frames/s, ~10 %
  bus load). Payloads come from a physically consistent drive: speed ramps, RPM
  follows speed through the gear ratio, wheel speeds follow speed. Each ECU has
  Gaussian jitter and clock drift. Safety messages carry an alive counter and a
  checksum.
* **Bus model.** A discrete-event CAN arbitration model: the lowest ID wins,
  frame time is computed from the DLC, and each node has a small TX queue.
  Because arbitration is modelled, flooding really starves legitimate ECUs,
  and normal traffic shows realistic queuing delays.
* **Attacks.** Each attack transforms the transmit requests before
  arbitration, so every attacker frame is labelled. All intensities and
  durations are configurable. The spoofer is "smart": it keeps a valid counter
  and checksum.
* **Detectors.**
  * Rules: whitelist, DLC, E2E checksum, reserved bits, DBC ranges, and a
    speed-vs-wheel plausibility check. Without a DBC it falls back to learned
    byte ranges.
  * Timing: learned per-ID period and inter-arrival quantiles, plus a
    missing-message check.
  * ML: 12 online features (inter-arrival ratio, window rate, per-ID window
    share, ID entropy, payload entropy, byte deltas, Hamming distance,
    payload z-score, and others).
* **Streaming.** `StreamDetector` runs rules and timing per frame and ML per
  50 ms window. sklearn's IsolationForest scoring was about 14 ms per window,
  so the fitted forest is compiled into flat numpy arrays. This scorer is
  numerically identical to sklearn (tested) and about 8× faster.

## Setup

Python 3.10+.

```bash
pip install -r requirements.txt
```

Optional real virtual CAN on Linux:

```bash
sudo modprobe vcan && sudo ip link add dev vcan0 type vcan && sudo ip link set up vcan0
```

Without Linux vcan, everything also runs on python-can's built-in `virtual`
interface; that is what the tests and the demo use.

## Usage

```bash
# 1. Generate the labelled dataset (~32 min drive, ~875k frames, ~40 MB)
python -m attacks.scenario --out data            # add --quick for a 1/4-length version

# 2. Train, tune, test, benchmark, plot -> results/, docs/results.md, docs/figures/
python -m eval.evaluate                          # a few minutes

# 3. Requirement-by-requirement test report -> docs/test_report.md
python -m eval.requirements

# 4. Live streaming demo on a python-can virtual bus (uses models from step 2)
python scripts/live_demo.py --seconds 30

# Unit and integration tests (47 tests, ~1 min)
python -m pytest
```

Run a single configurable attack, or use a real `vcan0`:

```bash
python -m sim.traffic_generator --duration 300 --out data/normal.csv
python -m sim.bus_player data/frames.csv --interface socketcan --channel vcan0 --start 1530 &
python -m ids.stream_detector --interface socketcan --channel vcan0 --artifacts results/models
```

Attack parameters live in `attacks/scenario.py::sample_attack` and in each
attack class. For example: `FloodAttack(start, duration, arb_id=0x000,
rate_hz=4000)` or `SpoofAttack(start, duration, target_id=0x0B4,
set_values={"speed_kph": 0})`.

Public datasets: `data/loaders.py` parses the HCRL Car-Hacking format. Use
`RuleDetector(profile, ecus={})` there, since there is no DBC.

## Evaluation method

* **Split by time.** One continuous drive is divided into blocks: `train` (8
  min, clean) → `val` (5 min, 2× every attack) → one 150 s test block per
  attack type (4 instances each, randomised intensity and duration) →
  `test_mixed` → `test_clean`. Adjacent frames are never shuffled across
  splits.
* **Unsupervised models see only normal traffic.** This is enforced: fitting
  on labelled attacks raises an error. Thresholds are tuned on `val` to
  maximise F1 subject to FPR ≤ 0.5 %.
* **Supervised RandomForest** is trained on `val` labels and reported as an
  upper bound.
* **Metrics:**
  * frame level: precision, recall, F1 and FPR per block;
  * event level: detection per attack instance and latency from attack start
    to first alert (ML latency includes the 50 ms window);
  * false alarms per hour outside attack windows.
* **Ensemble** = rules OR timing OR IsolationForest.

## Findings

* **The layers are complementary.**
  * Rules are perfect on flooding and fuzzing but blind to in-range spoofs
    unless a plausibility check applies.
  * Timing catches anything that adds frames to a periodic stream and is the
    only layer that detects suppression, but it misses slow fuzzing.
  * IsolationForest is the best single detector for spoofing (F1 0.99).
  * The ensemble detects every instance, most within 1-5 ms.
* **Frame-level precision for spoofing and replay is capped by collateral
  flags.** When a forged frame lands next to a genuine one, the genuine frame
  can also look early or inconsistent. The ensemble's spoofing F1 (0.86) is
  therefore lower than IsolationForest alone (0.99). Event-level alerting with
  de-duplication hides this from the operator: there were 0 false alarms
  outside attack windows.
* **One-Class SVM** needed care. With the default `gamma` the RBF kernel sum
  drops to exactly 0 for every strong outlier, so attacks and normal outliers
  tie. A signed-log transform and `gamma=1e-3` fixed the ties. Even so, under
  the 0.5 % FPR constraint it only catches flooding and some fuzzing.
* **Replay is the hardest attack**; the best frame-level F1 is 0.72 (timing).
  A payload-memory hint lets the classifier label it correctly as replay.

## Limitations and next steps

* The traffic is synthetic, so real captures will be noisier. The next step is
  running the pipeline on HCRL Car-Hacking or ROAD with `data/loaders.py` and
  comparing the results.
* Signals are stationary by design (no odometer or fuel drift). Slowly drifting
  signals would need spec-based ranges, which the rules already support, or
  periodic re-profiling for the ML layer.
* A masquerade attack (silence the ECU, then send at its exact period with
  plausible values) evades timing. Only authentication (SecOC) fully closes it;
  see the threat model.
* The hot path could be ported to C++. Rules and timing are ~16 µs/frame in
  Python; features plus ML are ~100 µs/frame.

## Repository layout

```
README.md
docs/        threat_model.md  requirements.md  test_report.md  results.md  figures/
sim/         vehicle.py  ecus.py  traffic_generator.py  bus.py  bus_player.py  frame.py
attacks/     base.py  flood.py  fuzz.py  spoof.py  replay.py  suppress.py  scenario.py
ids/         profile.py  rules.py  timing.py  features.py  ml_models.py  classify.py
             alerts.py  stream_detector.py  verdict.py
eval/        evaluate.py  metrics.py  benchmark.py  plots.py  requirements.py
data/        loaders.py  samples/ (small labelled excerpts; full data is regenerated)
results/     results.json  alerts_test.jsonl
scripts/     live_demo.py  export_samples.py
tests/       47 pytest tests; test_reqN_* map to REQ-N
```
