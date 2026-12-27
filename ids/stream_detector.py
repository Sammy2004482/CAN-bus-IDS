"""Streaming detector: read frames live off a CAN bus and emit alerts.

Rule and timing layers run on every frame as it arrives (lowest latency). ML
models need a feature vector per frame but are expensive to call one row at a
time, so frames are buffered and scored in small time windows
(``window_s``, default 50 ms); their alerts are stamped with the window-close
time so reported latency includes that buffering.

The same class is used offline by :mod:`eval.evaluate` (with ``record=True``
to keep per-frame scores), so evaluated and deployed behaviour are identical.

CLI (live on a bus)::

    python -m ids.stream_detector --interface socketcan --channel vcan0 \
        --artifacts results/models --alerts results/live_alerts.jsonl
"""
from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, field

import numpy as np

from ids.alerts import Alert, AlertManager, JsonlAlertSink
from ids.classify import PayloadMemory, infer_attack_type
from ids.features import FeatureExtractor
from ids.ml_models import ScoredModel
from ids.profile import TrafficProfile
from ids.rules import RuleDetector
from ids.timing import TimingDetector
from sim.frame import Frame


@dataclass
class LayerRecord:
    """Per-frame output of one layer, kept when ``record=True``."""

    flags: list[bool] = field(default_factory=list)
    scores: list[float] = field(default_factory=list)


def frame_from_message(msg) -> Frame:
    """Convert a ``can.Message`` to a :class:`Frame`."""
    return Frame(msg.timestamp, msg.arbitration_id, msg.dlc, bytes(msg.data))


class StreamDetector:
    """Runs the enabled detection layers over a live or recorded frame stream."""

    def __init__(self, profile: TrafficProfile, models: dict[str, ScoredModel] | None = None,
                 use_rules: bool = True, use_timing: bool = True, window_s: float = 0.05,
                 feature_window_s: float = 0.1, cooldown: float = 1.0,
                 sink: JsonlAlertSink | None = None, record: bool = False, ecus=None,
                 defer_ml: bool = False, warmup_s: float = 0.5):
        self.profile = profile
        self.rules = RuleDetector(profile, ecus=ecus) if use_rules else None
        self.timing = TimingDetector(profile) if use_timing else None
        self.models = dict(models or {})
        self.window_s = window_s
        self.features = FeatureExtractor(profile, feature_window_s)
        self.memory = PayloadMemory()
        self.alerts = AlertManager(cooldown, sink)
        self.record = record
        # Offline only: keep features and window-close times, then score every
        # window in one batch at flush(). Alerts are identical to live mode.
        self.defer_ml = defer_ml
        # Window features are meaningless until the window has filled, so the
        # ML layers stay silent for the first ``warmup_s`` of a stream.
        self.warmup_s = max(warmup_s, feature_window_s)
        self._t_first: float | None = None
        self._deferred: list[tuple[float, list[Frame], list[list[float]], list[bool]]] = []
        self.records: dict[str, LayerRecord] = {}
        for name in (["rules"] if self.rules else []) + (["timing"] if self.timing else []) + list(self.models):
            self.records[name] = LayerRecord()
        self.missing_events = []
        self.frames_processed = 0
        self._buf_frames: list[Frame] = []
        self._buf_feats: list[list[float]] = []
        self._buf_replayed: list[bool] = []
        self._win_start: float | None = None

    # -- per-frame path -------------------------------------------------
    def process(self, frame: Frame) -> list[Alert]:
        """Consume one frame; return any alerts it (or a closed window) raised."""
        self.frames_processed += 1
        if self._t_first is None:
            self._t_first = frame.timestamp
        out: list[Alert] = []
        feats = self.features.update(frame)
        replayed = self.memory.seen(frame.arb_id, frame.data)
        suspicious = False

        for layer in (self.rules, self.timing):
            if layer is None:
                continue
            verdict = layer.check(frame)
            if self.record:
                rec = self.records[layer.name]
                rec.flags.append(verdict.flagged)
                rec.scores.append(verdict.score)
            if verdict.flagged:
                suspicious = True
                kind = infer_attack_type(verdict.reasons, feats, replayed)
                alert = self.alerts.observe(layer.name, kind, frame.arb_id, frame.timestamp,
                                            frame.timestamp, verdict.score, verdict.reasons)
                if alert:
                    out.append(alert)

        if self.timing is not None:
            for ev in self.timing.check_missing(frame.timestamp):
                self.missing_events.append(ev)
                kind = infer_attack_type(("missing",), feats, False)
                conf = min(1.0, 0.5 + 0.1 * ev.silent_for / ev.period)
                alert = self.alerts.observe("timing", kind, ev.arb_id, ev.timestamp,
                                            ev.timestamp, conf, ("missing",))
                if alert:
                    out.append(alert)

        if not suspicious:
            self.memory.add(frame.timestamp, frame.arb_id, frame.data)

        if self.models:
            if self._win_start is None:
                self._win_start = frame.timestamp
            self._buf_frames.append(frame)
            self._buf_feats.append(feats)
            self._buf_replayed.append(replayed)
            if frame.timestamp - self._win_start >= self.window_s:
                out.extend(self._score_window(frame.timestamp))
        return out

    def _score_window(self, now: float) -> list[Alert]:
        if self.defer_ml:
            self._deferred.append((now, self._buf_frames, self._buf_feats, self._buf_replayed))
            self._buf_frames, self._buf_feats, self._buf_replayed = [], [], []
            self._win_start = None
            return []
        X = np.asarray(self._buf_feats, dtype=float)
        scores = {name: model.score(X) for name, model in self.models.items()}
        out = self._alerts_for_window(now, self._buf_frames, self._buf_feats,
                                      self._buf_replayed, scores)
        self._buf_frames, self._buf_feats, self._buf_replayed = [], [], []
        self._win_start = None
        return out

    def _alerts_for_window(self, now, frames, feats, replayed, scores) -> list[Alert]:
        out: list[Alert] = []
        for name, model in self.models.items():
            scores_m = scores[name]
            flags = scores_m >= model.threshold
            warm = self._t_first + self.warmup_s
            if frames and frames[0].timestamp < warm:
                flags &= np.array([f.timestamp >= warm for f in frames])
            if self.record:
                rec = self.records[name]
                rec.flags.extend(flags.tolist())
                rec.scores.extend(scores_m.tolist())
            scale = model.meta.get("score_scale", 1.0) or 1.0
            for i in np.flatnonzero(flags):
                frame = frames[i]
                kind = infer_attack_type(("ml",), feats[i], replayed[i])
                conf = float(min(1.0, 0.5 + 0.5 * (scores_m[i] - model.threshold) / scale))
                alert = self.alerts.observe(name, kind, frame.arb_id, now, frame.timestamp,
                                            conf, ("ml",))
                if alert:
                    out.append(alert)
        return out

    def flush(self) -> list[Alert]:
        """Score any partially filled ML window (call at end of stream)."""
        out: list[Alert] = []
        if self._buf_frames:
            out = self._score_window(self._buf_frames[-1].timestamp)
        if self._deferred:
            X = np.asarray([f for _, _, feats, _ in self._deferred for f in feats], dtype=float)
            all_scores = {name: m.score(X) for name, m in self.models.items()}
            pos = 0
            for now, frames, feats, replayed in self._deferred:
                n = len(frames)
                window_scores = {k: v[pos:pos + n] for k, v in all_scores.items()}
                out.extend(self._alerts_for_window(now, frames, feats, replayed, window_scores))
                pos += n
            self._deferred = []
            self.alerts.alerts.sort(key=lambda a: a.timestamp)
        return out

    def run_frames(self, frames) -> list[Alert]:
        """Process an iterable of frames offline; returns all alerts."""
        for frame in frames:
            self.process(frame)
        self.flush()
        return self.alerts.alerts

    # -- live bus -------------------------------------------------------
    def run_bus(self, bus, duration: float | None = None, max_frames: int | None = None,
                on_alert=None, idle_timeout: float = 0.5) -> list[Alert]:
        """Read from a ``can.BusABC`` until ``duration``/``max_frames``/idle."""
        t_end = time.monotonic() + duration if duration else None
        n = 0
        while True:
            if t_end is not None and time.monotonic() >= t_end:
                break
            if max_frames is not None and n >= max_frames:
                break
            msg = bus.recv(timeout=idle_timeout)
            if msg is None:
                if duration is None and max_frames is None:
                    break
                continue
            n += 1
            for alert in self.process(frame_from_message(msg)):
                if on_alert:
                    on_alert(alert)
        for alert in self.flush():
            if on_alert:
                on_alert(alert)
        return self.alerts.alerts

    def layer_arrays(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        rec = self.records[name]
        return np.asarray(rec.flags, dtype=bool), np.asarray(rec.scores, dtype=float)


def load_detector(artifacts_dir: str, models: list[str], **kwargs) -> StreamDetector:
    """Build a detector from the artifacts written by :mod:`eval.evaluate`."""
    from pathlib import Path
    root = Path(artifacts_dir)
    profile = TrafficProfile.load(root / "profile.json")
    loaded = {m: ScoredModel.load(root / f"{m}.joblib") for m in models}
    return StreamDetector(profile, loaded, **kwargs)


def main() -> None:
    import can

    parser = argparse.ArgumentParser(description="Live CAN intrusion detection")
    parser.add_argument("--interface", default="socketcan", help="python-can interface")
    parser.add_argument("--channel", default="vcan0")
    parser.add_argument("--artifacts", default="results/models")
    parser.add_argument("--models", default="iforest", help="comma list, '' for none")
    parser.add_argument("--alerts", default="results/live_alerts.jsonl")
    parser.add_argument("--duration", type=float, default=None)
    args = parser.parse_args()

    sink = JsonlAlertSink(args.alerts)
    models = [m for m in args.models.split(",") if m]
    det = load_detector(args.artifacts, models, sink=sink)
    with can.Bus(interface=args.interface, channel=args.channel) as bus:
        print(f"listening on {args.interface}:{args.channel} (Ctrl-C to stop)")
        try:
            det.run_bus(bus, duration=args.duration or 1e12, on_alert=lambda a: print(
                f"[{a.timestamp:.3f}] {a.detector:<7} {a.attack_type:<11} "
                f"id=0x{a.arb_id:03X} conf={a.confidence:.2f} {','.join(a.reasons)}"))
        except KeyboardInterrupt:
            pass
    sink.close()
    print(f"{det.frames_processed} frames, {len(det.alerts.alerts)} alerts -> {args.alerts}")


if __name__ == "__main__":
    main()
