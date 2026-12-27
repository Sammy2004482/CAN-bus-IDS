"""Figures for the results report (static PNGs for the README/docs)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

from ids.alerts import Alert  # noqa: E402

# Validated categorical palette (light mode), fixed slot order.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_2 = "#52514e"
GRID = "#e4e3df"
ATTACK_COLORS = {"flooding": SERIES[0], "fuzzing": SERIES[1], "spoofing": SERIES[2],
                 "replay": SERIES[3], "suppression": SERIES[4]}
MODEL_COLORS = {"iforest": SERIES[0], "ocsvm": SERIES[1], "rf": SERIES[2]}


def _style(ax) -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9)
    ax.xaxis.label.set_color(TEXT_2)
    ax.yaxis.label.set_color(TEXT_2)
    ax.title.set_color(TEXT)


def _fig(*args, **kwargs):
    fig, axes = plt.subplots(*args, **kwargs)
    fig.patch.set_facecolor(SURFACE)
    return fig, axes


def plot_pr_roc(labels: np.ndarray, scores: dict[str, np.ndarray],
                thresholds: dict[str, float], points: dict[str, tuple[float, float, float]],
                out: Path) -> None:
    """PR and ROC curves for the ML models, with chosen operating points.

    ``points`` maps rule/timing detectors to (precision, recall, fpr) so the
    fixed-decision layers appear as single points on the same axes.
    """
    fig, (ax_pr, ax_roc) = _fig(1, 2, figsize=(11, 4.4))
    for name, s in scores.items():
        color = MODEL_COLORS.get(name, SERIES[6])
        p, r, thr = precision_recall_curve(labels, s)
        ax_pr.plot(r, p, color=color, linewidth=2, label=name)
        fpr, tpr, rthr = roc_curve(labels, s)
        ax_roc.plot(fpr, tpr, color=color, linewidth=2, label=name)
        t = thresholds[name]
        flag = s >= t
        tp = np.sum(flag & labels)
        op_p = tp / max(flag.sum(), 1)
        op_r = tp / max(labels.sum(), 1)
        op_f = np.sum(flag & ~labels) / max((~labels).sum(), 1)
        ax_pr.plot(op_r, op_p, "o", color=color, markersize=8, markeredgecolor=SURFACE, markeredgewidth=2)
        ax_roc.plot(op_f, op_r, "o", color=color, markersize=8, markeredgecolor=SURFACE, markeredgewidth=2)
    markers = {"rules": "s", "timing": "D", "ensemble": "*"}
    for name, (p, r, f) in points.items():
        ax_pr.plot(r, p, markers.get(name, "^"), color=TEXT_2, markersize=9, label=f"{name} (fixed)")
        ax_roc.plot(f, r, markers.get(name, "^"), color=TEXT_2, markersize=9, label=f"{name} (fixed)")
    ax_pr.set(xlabel="Recall", ylabel="Precision", title="Precision / recall (all test frames)",
              xlim=(0, 1.01), ylim=(0, 1.02))
    ax_roc.set(xlabel="False positive rate (log)", ylabel="True positive rate",
               title="ROC (dots = tuned threshold)", xscale="log", xlim=(1e-5, 1), ylim=(0, 1.02))
    for ax in (ax_pr, ax_roc):
        _style(ax)
    ax_pr.legend(frameon=False, fontsize=8, loc="lower left", labelcolor=TEXT_2)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def plot_threshold(labels: np.ndarray, scores: np.ndarray, threshold: float, name: str,
                   out: Path) -> None:
    """Precision, recall and FPR against the decision threshold (validation)."""
    order = np.argsort(-scores)
    s, y = scores[order], labels[order].astype(bool)
    tp, fp = np.cumsum(y), np.cumsum(~y)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / max(y.sum(), 1)
    fpr = fp / max((~y).sum(), 1)
    step = max(len(s) // 4000, 1)
    fig, ax = _fig(figsize=(7, 4))
    ax.plot(s[::step], precision[::step], color=SERIES[0], linewidth=2, label="precision")
    ax.plot(s[::step], recall[::step], color=SERIES[1], linewidth=2, label="recall")
    ax.plot(s[::step], fpr[::step], color=SERIES[2], linewidth=2, label="false positive rate")
    ax.axvline(threshold, color=TEXT_2, linestyle="--", linewidth=1)
    ax.annotate("chosen threshold", (threshold, 0.5), xytext=(6, 0), textcoords="offset points",
                color=TEXT_2, fontsize=8)
    lo, hi = np.quantile(scores, [0.01, 1.0])
    ax.set(xlim=(lo, hi), ylim=(0, 1.02), xlabel=f"{name} anomaly score",
           title=f"{name}: threshold tuning on the validation block")
    _style(ax)
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT_2)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def plot_timeline(attacks: list[dict], alerts_by_detector: dict[str, list[Alert]],
                  frame_times: np.ndarray, t0: float, t1: float, out: Path) -> None:
    """Attack windows (shaded) vs. when each detector fired, plus bus rate."""
    detectors = list(alerts_by_detector)
    fig, (ax_rate, ax) = _fig(2, 1, figsize=(12, 1.6 + 0.45 * len(detectors) + 1.6),
                              sharex=True, gridspec_kw={"height_ratios": [1, 2.2]})
    bins = np.arange(t0, t1 + 0.5, 0.5)
    counts, _ = np.histogram(frame_times, bins)
    ax_rate.plot(bins[:-1], counts / 0.5, color=TEXT_2, linewidth=1.2)
    ax_rate.set(ylabel="frames/s", title="Mixed-attack test block: attack windows vs. alerts")
    seen = set()
    for atk in attacks:
        color = ATTACK_COLORS[atk["kind"]]
        for a in (ax_rate, ax):
            a.axvspan(atk["start"], atk["end"], color=color, alpha=0.22, linewidth=0,
                      label=atk["kind"] if a is ax and atk["kind"] not in seen else None)
        seen.add(atk["kind"])
        ax.annotate(atk["kind"], (atk["start"], len(detectors) - 0.35), fontsize=8, color=TEXT_2)
    for row, name in enumerate(reversed(detectors)):
        ts = [a.timestamp for a in alerts_by_detector[name] if t0 <= a.timestamp < t1]
        ax.plot(ts, [row] * len(ts), "|", color=TEXT, markersize=14, markeredgewidth=2)
    ax.set_yticks(range(len(detectors)), list(reversed(detectors)))
    ax.set(xlabel="time (s)", ylim=(-0.7, len(detectors) - 0.1), xlim=(t0, t1))
    for a in (ax_rate, ax):
        _style(a)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.28),
              ncol=5, labelcolor=TEXT_2)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def plot_f1_by_attack(table: dict[str, dict[str, float | None]], out: Path) -> None:
    """Grouped bars: frame-level F1 per attack type for each detector."""
    detectors = list(table)
    kinds = [k for k in ("flooding", "fuzzing", "spoofing", "replay", "mixed")]
    x = np.arange(len(kinds))
    width = 0.8 / len(detectors)
    fig, ax = _fig(figsize=(10, 4))
    for i, det in enumerate(detectors):
        vals = [table[det].get(k) or 0.0 for k in kinds]
        ax.bar(x + i * width - 0.4 + width / 2, vals, width * 0.9, color=SERIES[i % len(SERIES)],
               label=det)
    ax.set_xticks(x, kinds)
    ax.set(ylabel="F1 (frame level)", ylim=(0, 1.05), title="Frame-level F1 by attack type")
    _style(ax)
    ax.legend(frameon=False, fontsize=8, ncol=len(detectors), loc="upper center",
              bbox_to_anchor=(0.5, -0.1), labelcolor=TEXT_2)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
