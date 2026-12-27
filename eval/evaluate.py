"""End-to-end evaluation: train, tune, test, benchmark, plot, report.

Pipeline (all splits by time, see :mod:`attacks.scenario`):

1. Learn the traffic profile and fit the unsupervised models (Isolation
   Forest, One-Class SVM) on the clean ``train`` block only.
2. Tune ML thresholds on the ``val`` block (max F1 subject to FPR <= 0.5 %)
   and fit the supervised Random Forest (upper bound) on ``val`` labels.
3. Stream every test block through :class:`ids.stream_detector.StreamDetector`
   and compute frame-level metrics, per-attack event detection and latency,
   and false alarms.
4. Benchmark throughput/CPU, draw figures, write ``results/results.json`` and
   ``docs/results.md``.

CLI::

    python -m eval.evaluate                  # uses data/, generating it if needed
    python -m eval.evaluate --quick          # small dataset, for smoke tests
"""
from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import numpy as np

from attacks.scenario import ATTACK_KINDS, load_dataset, save_dataset, slice_frames
from eval.benchmark import run_benchmarks
from eval.metrics import event_metrics, false_alarms, frame_metrics
from eval.plots import plot_f1_by_attack, plot_pr_roc, plot_threshold, plot_timeline
from ids.alerts import JsonlAlertSink
from ids.features import extract_features
from ids.ml_models import (make_isolation_forest, make_one_class_svm, make_random_forest,
                           tune_threshold)
from ids.profile import TrafficProfile
from ids.stream_detector import StreamDetector

ENSEMBLE = ("rules", "timing", "iforest")
DETECTORS = ("rules", "timing", "iforest", "ocsvm", "rf", "ensemble")
MAX_FPR = 0.005
OCSVM_TRAIN = 10_000


def _labels(frames) -> np.ndarray:
    return np.array([f.label for f in frames], dtype=bool)


def train_models(train, val, seed: int = 0):
    """Fit profile + models on train (normal only), tune/fit on val."""
    if val[0].timestamp <= train[-1].timestamp:
        raise AssertionError("validation data must come strictly after training data")
    profile = TrafficProfile.learn(train)
    X_tr = extract_features(train, profile)
    X_va = extract_features(val, profile)
    y_va = _labels(val)

    iforest = make_isolation_forest(seed).fit(X_tr)
    rng = np.random.default_rng(seed)
    sub = rng.choice(len(X_tr), size=min(OCSVM_TRAIN, len(X_tr)), replace=False)
    ocsvm = make_one_class_svm().fit(X_tr[np.sort(sub)])
    val_scores = {}
    for model in (iforest, ocsvm):
        s = model.score(X_va)
        val_scores[model.name] = s
        model.threshold = tune_threshold(s, y_va, MAX_FPR)
        model.meta["score_scale"] = float(np.std(s[~y_va])) or 1.0
        model.meta["trained_on"] = "train block, normal frames only"
    rf = make_random_forest(seed).fit(X_va, y_va.astype(int))
    rf.threshold = 0.5
    rf.meta["score_scale"] = 0.5
    rf.meta["trained_on"] = "val block, labelled"
    return profile, {"iforest": iforest, "ocsvm": ocsvm, "rf": rf}, (y_va, val_scores)


def run(data_dir: str = "data", out_dir: str = "results", docs_dir: str = "docs",
        quick: bool = False, seed: int = 7, bench_frames: int = 100_000) -> dict:
    data_dir, out_dir, docs_dir = Path(data_dir), Path(out_dir), Path(docs_dir)
    fig_dir = docs_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "models").mkdir(parents=True, exist_ok=True)
    if not (data_dir / "frames.csv").exists():
        print(f"generating dataset in {data_dir} ...")
        save_dataset(data_dir, seed=seed, quick=quick)
    frames, meta = load_dataset(data_dir)
    blocks = {b["name"]: b for b in meta["blocks"]}
    test_blocks = [b for b in meta["blocks"] if b["name"].startswith("test_")]

    train = slice_frames(frames, blocks["train"]["start"], blocks["train"]["end"])
    val = slice_frames(frames, blocks["val"]["start"], blocks["val"]["end"])
    test = slice_frames(frames, test_blocks[0]["start"], test_blocks[-1]["end"])
    assert train[-1].timestamp < val[0].timestamp < test[0].timestamp, "time split violated"
    print(f"train {len(train)} / val {len(val)} / test {len(test)} frames")

    profile, models, (y_va, val_scores) = train_models(train, val)
    profile.save(out_dir / "models" / "profile.json")
    for name, model in models.items():
        model.save(out_dir / "models" / f"{name}.joblib")

    print("streaming test blocks through the detector ...")
    sink = JsonlAlertSink(out_dir / "alerts_test.jsonl")
    det = StreamDetector(profile, models, record=True, defer_ml=True, sink=None)
    det.run_frames(test)
    for alert in det.alerts.alerts:
        sink.write(alert)
    sink.close()

    y = _labels(test)
    ts = np.array([f.timestamp for f in test])
    flags = {name: det.layer_arrays(name)[0] for name in det.records}
    scores = {name: det.layer_arrays(name)[1] for name in models}
    flags["ensemble"] = flags["rules"] | flags["timing"] | flags["iforest"]
    alerts_by = {name: [a for a in det.alerts.alerts if a.detector == name]
                 for name in det.records}
    alerts_by["ensemble"] = sorted((a for a in det.alerts.alerts if a.detector in ENSEMBLE),
                                   key=lambda a: a.timestamp)

    results: dict = {"dataset": meta["bus"], "blocks": meta["blocks"], "frame": {},
                     "events": {}, "false_alarms": {}, "thresholds": {}}
    for name, m in models.items():
        results["thresholds"][name] = m.threshold
    for det_name in DETECTORS:
        results["frame"][det_name] = {}
        results["events"][det_name] = {}
        for b in test_blocks:
            mask = (ts >= b["start"]) & (ts < b["end"])
            results["frame"][det_name][b["name"]] = frame_metrics(flags[det_name][mask], y[mask])
            results["events"][det_name][b["name"]] = event_metrics(alerts_by[det_name], b["attacks"])
        results["frame"][det_name]["all_test"] = frame_metrics(flags[det_name], y)
        all_attacks = [a for b in test_blocks for a in b["attacks"]]
        results["false_alarms"][det_name] = {
            "all_test": false_alarms(alerts_by[det_name], all_attacks, test[0].timestamp,
                                     test[-1].timestamp),
            "test_clean": false_alarms(alerts_by[det_name], [], blocks["test_clean"]["start"],
                                       blocks["test_clean"]["end"]),
        }

    print("benchmarking ...")
    # Benchmark on the mixed block: representative traffic, not a pure flood.
    bench_set = slice_frames(frames, blocks["test_mixed"]["start"], blocks["test_mixed"]["end"])
    bench = run_benchmarks(bench_set[:bench_frames], profile, {"iforest": models["iforest"]})
    results["performance"] = bench
    results["platform"] = {"python": platform.python_version(), "machine": platform.machine(),
                           "processor": platform.processor() or platform.machine()}

    # Figures
    fixed = {}
    for name in ("rules", "timing", "ensemble"):
        fm = results["frame"][name]["all_test"]
        fixed[name] = (fm["precision"] or 0.0, fm["recall"] or 0.0, fm["fpr"] or 0.0)
    plot_pr_roc(y, scores, {n: m.threshold for n, m in models.items()}, fixed,
                fig_dir / "pr_roc.png")
    plot_threshold(y_va, val_scores["iforest"], models["iforest"].threshold, "iforest",
                   fig_dir / "threshold_iforest.png")
    mixed = blocks["test_mixed"]
    mask = (ts >= mixed["start"]) & (ts < mixed["end"])
    plot_timeline(mixed["attacks"], {k: alerts_by[k] for k in DETECTORS}, ts[mask],
                  mixed["start"], mixed["end"], fig_dir / "timeline_mixed.png")
    f1_table = {d: {k: results["frame"][d][f"test_{k}"]["f1"] for k in
                    ("flooding", "fuzzing", "spoofing", "replay", "mixed")} for d in DETECTORS}
    plot_f1_by_attack(f1_table, fig_dir / "f1_by_attack.png")

    (out_dir / "results.json").write_text(json.dumps(results, indent=1, default=float))
    (docs_dir / "results.md").write_text(render_markdown(results))
    print(f"wrote {out_dir / 'results.json'} and {docs_dir / 'results.md'}")
    return results


# -- report ---------------------------------------------------------------
def _fmt(v, pct: bool = False, digits: int = 3) -> str:
    if v is None:
        return "n/a"
    return f"{100 * v:.2f}%" if pct else f"{v:.{digits}f}"


def summarize_events(rows: list[dict]) -> dict:
    lat = [r["latency_ms"] for r in rows if r["detected"]]
    return {"n": len(rows), "detected": sum(r["detected"] for r in rows),
            "median_ms": float(np.median(lat)) if lat else None,
            "max_ms": float(max(lat)) if lat else None,
            "type_match": sum(r["type_match"] for r in rows)}


def render_markdown(res: dict) -> str:
    lines = ["# Results", "",
             "Generated by `python -m eval.evaluate`; do not edit by hand.", "",
             f"Dataset: {res['dataset']['frames']:,} frames over {res['dataset']['duration']:.0f} s "
             f"of simulated driving, clean bus load {100 * res['dataset']['bus_load']:.1f}% "
             "(average over the whole capture, including floods).", "",
             "Train (normal only) → validation (threshold tuning, RF training) → test blocks, "
             "split by time. ML thresholds are tuned for max F1 with FPR ≤ 0.5% on validation.", "",
             "## Frame-level metrics per attack type (test blocks)", "",
             "Each cell: precision / recall / F1, and false-positive rate over the normal frames "
             "of the same block. Suppression sends no attack frames, so it only has event-level "
             "results (below).", "",
             "| Detector | " + " | ".join(ATTACK_KINDS[:4]) + " | mixed | clean (FPR) |",
             "|---|" + "---|" * 6]
    for det in DETECTORS:
        cells = []
        for k in list(ATTACK_KINDS[:4]) + ["mixed"]:
            m = res["frame"][det][f"test_{k}"]
            cells.append(f"{_fmt(m['precision'], digits=2)} / {_fmt(m['recall'], digits=2)} / "
                         f"**{_fmt(m['f1'], digits=2)}**<br>FPR {_fmt(m['fpr'], pct=True)}")
        cells.append(_fmt(res["frame"][det]["test_clean"]["fpr"], pct=True))
        lines.append(f"| {det} | " + " | ".join(cells) + " |")

    lines += ["", "## Event-level detection and latency", "",
              "An attack instance is detected if the detector raises an alert between its start "
              "and 1 s after its end. Latency is attack start → first alert (ML alerts include "
              "the 50 ms scoring window). Cell: detected/total, median (max) latency in ms.", "",
              "| Detector | " + " | ".join(ATTACK_KINDS) + " | mixed | false alarms/h (clean) |",
              "|---|" + "---|" * 7]
    for det in DETECTORS:
        cells = []
        for k in list(ATTACK_KINDS) + ["mixed"]:
            s = summarize_events(res["events"][det][f"test_{k}"])
            lat = (f"{s['median_ms']:.0f} ({s['max_ms']:.0f})" if s["median_ms"] is not None
                   else "–")
            cells.append(f"{s['detected']}/{s['n']}, {lat}")
        fa = res["false_alarms"][det]["test_clean"]
        cells.append(f"{fa['count']} ({fa['per_hour']:.0f}/h)")
        lines.append(f"| {det} | " + " | ".join(cells) + " |")

    ens = [r for k in list(ATTACK_KINDS) + ["mixed"] for r in res["events"]["ensemble"][f"test_{k}"]]
    lines += ["", f"Attack-type attribution (ensemble): {sum(r['type_match'] for r in ens)}/"
              f"{len(ens)} detected instances had at least one alert naming the correct type; "
              f"first alert correct for {sum(r['first_type'] == r['kind'] for r in ens)}/{len(ens)}.",
              "", "## Throughput and CPU", "",
              f"Single Python process on {res['platform']['processor']} "
              f"(Python {res['platform']['python']}). A 500 kbit/s bus carries ≤ ~4,000 "
              "8-byte frames/s.", "",
              "| Stage | frames/s | µs/frame | CPU util |", "|---|---|---|---|"]
    for name, p in res["performance"].items():
        lines.append(f"| {name} | {p['fps']:,.0f} | {p['us_per_frame']:.1f} | "
                     f"{p['cpu_util_pct']:.0f}% |")
    lines += ["", "## Figures", "",
              "![PR and ROC](figures/pr_roc.png)", "",
              "![Threshold tuning](figures/threshold_iforest.png)", "",
              "![F1 by attack](figures/f1_by_attack.png)", "",
              "![Timeline](figures/timeline_mixed.png)", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate all detectors")
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", default="results")
    parser.add_argument("--docs", default="docs")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    run(args.data, args.out, args.docs, args.quick, args.seed)


if __name__ == "__main__":
    main()
