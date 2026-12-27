"""Frame-level and event-level IDS metrics."""
from __future__ import annotations

import numpy as np

from ids.alerts import Alert


def frame_metrics(flags: np.ndarray, labels: np.ndarray) -> dict:
    """Precision, recall, F1 and false-positive rate over frames.

    Precision/recall/F1 are ``None`` when undefined (no positive frames or no
    flagged frames), so they are not confused with a real 0.
    """
    flags = flags.astype(bool)
    labels = labels.astype(bool)
    tp = int(np.sum(flags & labels))
    fp = int(np.sum(flags & ~labels))
    fn = int(np.sum(~flags & labels))
    tn = int(np.sum(~flags & ~labels))
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = (2 * precision * recall / (precision + recall)
          if precision is not None and recall is not None and precision + recall else
          (0.0 if recall is not None else None))
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": precision,
            "recall": recall, "f1": f1, "fpr": fp / (fp + tn) if fp + tn else None}


def event_metrics(alerts: list[Alert], attacks: list[dict], grace: float = 1.0) -> list[dict]:
    """Per attack instance: was it detected, how fast, and as what type.

    An instance counts as detected if any alert is raised inside
    ``[start, end + grace]``; latency is from attack start to that alert.
    """
    times = np.array([a.timestamp for a in alerts]) if alerts else np.zeros(0)
    rows = []
    for atk in attacks:
        mask = (times >= atk["start"]) & (times <= atk["end"] + grace)
        hits = [alerts[i] for i in np.flatnonzero(mask)]
        first = hits[0] if hits else None
        rows.append({
            "kind": atk["kind"],
            "start": atk["start"],
            "end": atk["end"],
            "detected": first is not None,
            "latency_ms": 1e3 * (first.timestamp - atk["start"]) if first else None,
            "first_type": first.attack_type if first else None,
            "type_match": any(h.attack_type == atk["kind"] for h in hits) if hits else False,
        })
    return rows


def false_alarms(alerts: list[Alert], attacks: list[dict], t0: float, t1: float,
                 grace: float = 1.0) -> dict:
    """Alerts in ``[t0, t1)`` that fall outside every attack window."""
    windows = [(a["start"], a["end"] + grace) for a in attacks]
    n = sum(1 for a in alerts if t0 <= a.timestamp < t1
            and not any(s <= a.timestamp <= e for s, e in windows))
    hours = (t1 - t0) / 3600.0
    return {"count": n, "per_hour": n / hours if hours > 0 else None}
