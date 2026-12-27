"""Build docs/test_report.md: every requirement mapped to evidence and pass/fail.

Two kinds of evidence are combined:

* **Unit/integration tests** - pytest tests named ``test_reqN_*`` verify
  REQ-N on small targeted scenarios. They are run here via ``--junitxml``.
* **System evaluation** - metrics from ``results/results.json`` (written by
  ``python -m eval.evaluate``) verify the quantitative requirements on the
  full held-out test timeline.

CLI::

    python -m eval.requirements
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from datetime import date
from pathlib import Path

from sim.ecus import ECU_BY_ID

REQUIREMENTS = {
    "REQ-1": "Detect flooding within 100 ms of attack start.",
    "REQ-2": "Detect fuzzing within 100 ms of attack start.",
    "REQ-3": "Detect spoofing of a periodic signal within 200 ms of attack start.",
    "REQ-4": "Detect replay within 500 ms of attack start.",
    "REQ-5": "Detect suppression of a periodic ID within 5 of its periods (min 100 ms).",
    "REQ-6": "Frame false-positive rate on clean held-out traffic ≤ 0.1 % and ≤ 6 false alarms/hour.",
    "REQ-7": "Throughput on one core: rules+timing ≥ 20,000 frames/s; full pipeline with ML ≥ 4,000 frames/s.",
    "REQ-8": "Every alert carries timestamp, suspected attack type, offending ID and confidence (JSONL).",
    "REQ-9": "Profile and unsupervised models are trained on normal traffic only (enforced).",
    "REQ-10": "Streaming mode reads frames live from a python-can bus and emits alerts.",
    "REQ-11": "Train, validation and test data are split by time, never shuffled.",
    "REQ-12": "Simulator provides 6-10 ECUs with specified periods and small jitter.",
    "REQ-13": "Simulation is deterministic for a given seed.",
    "REQ-14": "Every logged frame has timestamp, ID, DLC, data and ground-truth label.",
    "REQ-15": "Every injected frame is labelled at frame level with its attack type.",
    "REQ-16": "Precision, recall, F1, FPR and latency are reported per attack type and detector.",
}


def run_pytest(junit: Path) -> dict[str, list[tuple[str, bool]]]:
    """Run the suite and map REQ-N -> [(test id, passed)]."""
    subprocess.run([sys.executable, "-m", "pytest", "-q", f"--junitxml={junit}"], check=False)
    by_req: dict[str, list[tuple[str, bool]]] = defaultdict(list)
    for case in ET.parse(junit).getroot().iter("testcase"):
        m = re.match(r"test_req(\d+)_", case.get("name", ""))
        if not m:
            continue
        failed = any(child.tag in ("failure", "error") for child in case)
        by_req[f"REQ-{m.group(1)}"].append((f"{case.get('classname')}::{case.get('name')}", not failed))
    return by_req


def system_checks(res: dict) -> dict[str, tuple[bool, str]]:
    """Quantitative requirements checked on the full evaluation."""
    ev = res["events"]["ensemble"]
    out = {}

    def latency_check(kind: str, limit_ms: float) -> tuple[bool, str]:
        rows = ev[f"test_{kind}"] + [r for r in ev["test_mixed"] if r["kind"] == kind]
        det = [r for r in rows if r["detected"]]
        worst = max((r["latency_ms"] for r in det), default=float("inf"))
        ok = len(det) == len(rows) and worst <= limit_ms
        return ok, f"ensemble detected {len(det)}/{len(rows)}, worst latency {worst:.0f} ms (limit {limit_ms:.0f})"

    out["REQ-1"] = latency_check("flooding", 100)
    out["REQ-2"] = latency_check("fuzzing", 100)
    out["REQ-3"] = latency_check("spoofing", 200)
    out["REQ-4"] = latency_check("replay", 500)

    attacks = [a for b in res["blocks"] if b["name"].startswith("test_") for a in b["attacks"]
               if a["kind"] == "suppression"]
    rows = ev["test_suppression"] + [r for r in ev["test_mixed"] if r["kind"] == "suppression"]
    ok, parts = True, []
    for atk in attacks:
        row = next(r for r in rows if r["start"] == atk["start"])
        limit = max(5 * ECU_BY_ID[atk["target_id"]].period, 0.1) * 1e3
        good = row["detected"] and row["latency_ms"] <= limit
        ok &= good
        lat = f"{row['latency_ms']:.0f}" if row["detected"] else "missed"
        parts.append(f"0x{atk['target_id']:03X}: {lat}/{limit:.0f} ms")
    out["REQ-5"] = (ok, "; ".join(parts))

    fpr = res["frame"]["ensemble"]["test_clean"]["fpr"]
    fa = res["false_alarms"]["ensemble"]["test_clean"]
    out["REQ-6"] = (fpr <= 0.001 and fa["per_hour"] <= 6,
                    f"clean-block FPR {100 * fpr:.3f} %, {fa['count']} false alarms ({fa['per_hour']:.1f}/h)")

    perf = res["performance"]
    rt = perf["pipeline_rules+timing"]["fps"]
    full = perf["pipeline_rules+timing+iforest"]["fps"]
    out["REQ-7"] = (rt >= 20_000 and full >= 4_000,
                    f"rules+timing {rt:,.0f} fps; rules+timing+iforest {full:,.0f} fps")

    kinds = ("flooding", "fuzzing", "spoofing", "replay")
    have = all(res["frame"][d][f"test_{k}"]["fpr"] is not None for d in res["frame"] for k in kinds)
    out["REQ-16"] = (have, "docs/results.md tables (frame + event level, 6 detectors x 6 blocks)")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", default="results/results.json")
    parser.add_argument("--out", default="docs/test_report.md")
    args = parser.parse_args()

    junit = Path("results/junit.xml")
    junit.parent.mkdir(parents=True, exist_ok=True)
    tests = run_pytest(junit)
    total = sum(1 for _ in ET.parse(junit).getroot().iter("testcase"))
    failed = sum(1 for c in ET.parse(junit).getroot().iter("testcase")
                 if any(ch.tag in ("failure", "error") for ch in c))
    res = json.loads(Path(args.results).read_text())
    system = system_checks(res)

    lines = ["# Test report", "",
             f"Generated by `python -m eval.requirements` on {date.today().isoformat()}; "
             "do not edit by hand.", "",
             f"Test suite: **{total - failed}/{total} passed**. System evaluation: "
             f"{res['dataset']['frames']:,} frames, {res['dataset']['duration']:.0f} s timeline "
             "(see [results.md](results.md)).", "",
             "| Req | Requirement | Unit / integration tests | System evaluation | Status |",
             "|---|---|---|---|---|"]
    all_ok = True
    for req, text in REQUIREMENTS.items():
        unit = tests.get(req, [])
        unit_ok = all(p for _, p in unit)
        unit_txt = "<br>".join(f"{'✅' if p else '❌'} `{name.split('::')[-1]}`" for name, p in unit) or "–"
        sys_ok, sys_txt = system.get(req, (True, "–"))
        if req in system:
            sys_txt = f"{'✅' if sys_ok else '❌'} {sys_txt}"
        ok = unit_ok and sys_ok and (unit or req in system)
        all_ok &= bool(ok)
        lines.append(f"| {req} | {text} | {unit_txt} | {sys_txt} | **{'PASS' if ok else 'FAIL'}** |")
    lines += ["", f"Overall: **{'all requirements pass' if all_ok else 'some requirements FAIL'}**.", ""]
    Path(args.out).write_text("\n".join(lines))
    print(f"wrote {args.out} ({'PASS' if all_ok else 'FAIL'})")


if __name__ == "__main__":
    main()
