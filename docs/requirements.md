# Requirements

Numbered, testable requirements. Each one maps to automated evidence in
[test_report.md](test_report.md), which `python -m eval.requirements`
regenerates. The report combines pytest tests named `test_reqN_*` with metrics
from the full evaluation.

Latency is measured from attack start to the first alert raised inside
`[start, end + 1 s]`.

## Detection

| ID | Requirement | Rationale | Verification |
|---|---|---|---|
| REQ-1 | The system shall detect **flooding** within **100 ms** of attack start. | A flood starves safety messages within a few periods. | Test + system evaluation |
| REQ-2 | The system shall detect **fuzzing** within **100 ms**. | Fuzzing can trigger undefined ECU behaviour. | Test + system evaluation |
| REQ-3 | The system shall detect **spoofing** of a periodic signal within **200 ms**. | Of the order of a driver or ADAS reaction time. | Test (speed, RPM, brake) + system evaluation |
| REQ-4 | The system shall detect **replay** within **500 ms**. | Replay is subtler; still well within an incident window. | Test + system evaluation |
| REQ-5 | The system shall detect **suppression** of a periodic ID within **5 of its periods** (at least 100 ms). | Receivers typically time out after a few missed periods. | Test (3 IDs) + system evaluation |
| REQ-6 | The frame-level false-positive rate on clean held-out traffic shall be **≤ 0.1 %**, with **≤ 6 false alarms per hour**. | Alert fatigue: at 400 frames/s, 0.1 % is still 1,440 flagged frames per hour, so alerts are de-duplicated into episodes. | Test + system evaluation |

## Performance

| ID | Requirement | Rationale | Verification |
|---|---|---|---|
| REQ-7 | On one CPU core, rules+timing shall process **≥ 20,000 frames/s** and the full pipeline with ML **≥ 4,000 frames/s**. | A 500 kbit/s bus carries at most about 4,000 8-byte frames/s. | Test + benchmark |

## Alerting and operation

| ID | Requirement | Verification |
|---|---|---|
| REQ-8 | Every alert shall include timestamp, suspected attack type, offending arbitration ID and a confidence score, written as JSON lines. | Test |
| REQ-9 | The traffic profile and the unsupervised models shall be trained only on normal traffic; training on labelled attack frames shall raise an error. | Test |
| REQ-10 | A streaming mode shall read frames live from a python-can bus (SocketCAN or virtual) and emit alerts while running. | Test on the python-can virtual bus |

## Data and evaluation methodology

| ID | Requirement | Verification |
|---|---|---|
| REQ-11 | Train, validation and test data shall be split by time (contiguous blocks), never shuffled. | Test + assertion in `eval/evaluate.py` |
| REQ-12 | The simulator shall provide 6-10 ECUs, each with its own ID, period and payload layout, with small send jitter. | Test |
| REQ-13 | Simulation shall be deterministic for a given seed. | Test |
| REQ-14 | Every logged frame shall include timestamp, ID, DLC, data bytes and a ground-truth label. | Test |
| REQ-15 | Every injected frame shall be labelled at frame level with its attack type. | Test |
| REQ-16 | Precision, recall, F1, FPR and detection latency shall be reported per attack type and per detector. | System evaluation (`docs/results.md`) |
