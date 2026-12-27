"""Fake ECU definitions: arbitration IDs, send periods and payload layouts.

This module plays the role of a DBC file. Each :class:`EcuSpec` describes one
periodic message: which signals it carries, how they are scaled into bytes,
their legal physical range, and (for safety-relevant messages) an AUTOSAR-E2E
style 4-bit alive counter and an 8-bit checksum.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Signal:
    """A scaled integer signal: ``physical = raw * scale + offset``."""

    name: str
    start_byte: int
    length: int
    scale: float
    offset: float = 0.0
    signed: bool = False
    minimum: float = 0.0
    maximum: float = 0.0

    def raw_bounds(self) -> tuple[int, int]:
        bits = 8 * self.length
        if self.signed:
            return -(1 << (bits - 1)), (1 << (bits - 1)) - 1
        return 0, (1 << bits) - 1

    def encode(self, value: float) -> bytes:
        lo, hi = self.raw_bounds()
        raw = int(round((value - self.offset) / self.scale))
        raw = max(lo, min(hi, raw))
        return raw.to_bytes(self.length, "big", signed=self.signed)

    def decode(self, data: bytes) -> float:
        raw = int.from_bytes(data[self.start_byte:self.start_byte + self.length],
                             "big", signed=self.signed)
        return raw * self.scale + self.offset


@dataclass(frozen=True)
class EcuSpec:
    """One ECU's periodic message."""

    name: str
    arb_id: int
    period: float
    dlc: int
    signals: tuple[Signal, ...]
    counter_byte: int | None = None
    checksum_byte: int | None = None
    jitter: float = 0.02  # std-dev of send-time jitter as a fraction of period

    def reserved_bytes(self) -> tuple[int, ...]:
        """Byte positions not used by any signal/counter/checksum (must be 0)."""
        used: set[int] = set()
        for sig in self.signals:
            used.update(range(sig.start_byte, sig.start_byte + sig.length))
        for extra in (self.counter_byte, self.checksum_byte):
            if extra is not None:
                used.add(extra)
        return tuple(i for i in range(self.dlc) if i not in used)

    def checksum(self, data: bytes | bytearray) -> int:
        """8-bit additive checksum over payload (excluding itself) and ID."""
        total = sum(b for i, b in enumerate(data) if i != self.checksum_byte)
        return (total + (self.arb_id & 0xFF) + (self.arb_id >> 8)) & 0xFF

    def encode(self, values: dict[str, float], counter: int = 0) -> bytes:
        """Build the payload from physical signal values."""
        buf = bytearray(self.dlc)
        for sig in self.signals:
            buf[sig.start_byte:sig.start_byte + sig.length] = sig.encode(values[sig.name])
        if self.counter_byte is not None:
            buf[self.counter_byte] = counter & 0x0F
        if self.checksum_byte is not None:
            buf[self.checksum_byte] = self.checksum(buf)
        return bytes(buf)

    def decode(self, data: bytes) -> dict[str, float]:
        """Decode physical signal values from a payload."""
        return {sig.name: sig.decode(data) for sig in self.signals}

    def counter(self, data: bytes) -> int | None:
        if self.counter_byte is None or len(data) <= self.counter_byte:
            return None
        return data[self.counter_byte] & 0x0F


S = Signal
ECUS: tuple[EcuSpec, ...] = (
    EcuSpec("ENGINE", 0x0A0, 0.010, 8, (
        S("rpm", 0, 2, 0.25, minimum=0, maximum=8000),
        S("throttle_pct", 2, 1, 0.5, minimum=0, maximum=100),
        S("engine_load_pct", 3, 1, 0.5, minimum=0, maximum=100),
    ), counter_byte=6, checksum_byte=7),
    EcuSpec("ABS_SPEED", 0x0B4, 0.020, 8, (
        S("speed_kph", 0, 2, 0.01, minimum=0, maximum=250),
    ), counter_byte=6, checksum_byte=7),
    EcuSpec("BRAKE", 0x0C0, 0.020, 4, (
        S("brake_bar", 0, 1, 1.0, minimum=0, maximum=200),
        S("brake_on", 1, 1, 1.0, minimum=0, maximum=1),
    ), counter_byte=2, checksum_byte=3),
    EcuSpec("STEERING", 0x0D0, 0.010, 6, (
        S("steer_deg", 0, 2, 0.1, signed=True, minimum=-720, maximum=720),
        S("steer_rate", 2, 2, 1.0, signed=True, minimum=-1000, maximum=1000),
    ), counter_byte=4, checksum_byte=5),
    EcuSpec("TRANSMISSION", 0x120, 0.050, 3, (
        S("gear", 0, 1, 1.0, minimum=0, maximum=7),
        S("trans_temp_c", 1, 1, 1.0, offset=-40, minimum=-40, maximum=150),
    )),
    EcuSpec("WHEELS", 0x1A0, 0.020, 8, (
        S("wheel_fl", 0, 2, 0.01, minimum=0, maximum=250),
        S("wheel_fr", 2, 2, 0.01, minimum=0, maximum=250),
        S("wheel_rl", 4, 2, 0.01, minimum=0, maximum=250),
        S("wheel_rr", 6, 2, 0.01, minimum=0, maximum=250),
    )),
    EcuSpec("ENGINE_TEMPS", 0x2C0, 0.100, 4, (
        S("coolant_c", 0, 1, 1.0, offset=-40, minimum=-40, maximum=150),
        S("oil_c", 1, 1, 1.0, offset=-40, minimum=-40, maximum=160),
        S("intake_c", 2, 1, 1.0, offset=-40, minimum=-40, maximum=80),
    )),
    EcuSpec("BODY", 0x3E0, 0.100, 2, (
        S("lights", 0, 1, 1.0, minimum=0, maximum=3),
        S("turn_signal", 1, 1, 1.0, minimum=0, maximum=3),
    )),
    EcuSpec("BATTERY", 0x4F0, 0.100, 4, (
        S("battery_v", 0, 2, 0.01, minimum=9, maximum=16),
        S("battery_a", 2, 2, 0.1, signed=True, minimum=-100, maximum=200),
    )),
)

ECU_BY_ID: dict[int, EcuSpec] = {ecu.arb_id: ecu for ecu in ECUS}
