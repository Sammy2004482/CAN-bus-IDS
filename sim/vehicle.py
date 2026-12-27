"""Physical vehicle model that drives the simulated ECU signals.

The model produces a smooth, internally consistent trace: a random driving
profile sets a target speed, the vehicle accelerates or brakes towards it with
bounded acceleration and jerk, the gearbox picks a gear from speed, RPM follows
speed through the gear ratio, and wheel speeds follow vehicle speed with a small
cornering differential. All signals are sampled on a fixed grid (``dt``) and
looked up by the ECUs at their own send times.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

GEAR_RATIOS = (3.6, 2.1, 1.4, 1.0, 0.8, 0.65)
FINAL_DRIVE = 3.9
WHEEL_RADIUS_M = 0.31
UPSHIFT_KPH = (15.0, 30.0, 50.0, 70.0, 95.0)  # speed at which gear n -> n+1
IDLE_RPM = 800.0

TARGET_SPEEDS = np.array([0.0, 20.0, 35.0, 50.0, 60.0, 80.0, 100.0, 120.0])
TARGET_PROBS = np.array([0.15, 0.1, 0.1, 0.2, 0.15, 0.12, 0.1, 0.08])

SIGNAL_NAMES = (
    "speed_kph", "rpm", "throttle_pct", "engine_load_pct", "brake_bar", "brake_on",
    "steer_deg", "steer_rate", "gear", "trans_temp_c", "coolant_c", "oil_c",
    "intake_c", "wheel_fl", "wheel_fr", "wheel_rl", "wheel_rr", "battery_v",
    "battery_a", "lights", "turn_signal",
)


@dataclass
class VehicleTrace:
    """Signals sampled every ``dt`` seconds starting at t = 0."""

    dt: float
    signals: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def duration(self) -> float:
        return len(self.signals["speed_kph"]) * self.dt

    def sample(self, t: float) -> dict[str, float]:
        """Return every signal's value at time ``t`` (zero-order hold)."""
        idx = min(max(int(t / self.dt), 0), len(self.signals["speed_kph"]) - 1)
        return {name: float(arr[idx]) for name, arr in self.signals.items()}


def _gear_for(speed_kph: float, current: int) -> int:
    """Pick a gear with 3 km/h hysteresis on downshifts."""
    gear = current
    while gear < 6 and speed_kph > UPSHIFT_KPH[gear - 1]:
        gear += 1
    while gear > 1 and speed_kph < UPSHIFT_KPH[gear - 2] - 3.0:
        gear -= 1
    return gear


def simulate_vehicle(duration: float, seed: int = 0, dt: float = 0.01) -> VehicleTrace:
    """Simulate a drive of ``duration`` seconds and return its signal trace.

    The same ``seed`` always yields the same trace.
    """
    rng = np.random.default_rng(seed)
    n = int(math.ceil(duration / dt)) + 1
    out = {name: np.zeros(n) for name in SIGNAL_NAMES}

    speed = 0.0          # km/h
    accel = 0.0          # m/s^2, jerk-limited
    target = 0.0
    seg_left = 5.0
    gear = 1
    rpm = IDLE_RPM
    throttle = 0.0
    steer = 0.0
    prev_steer = 0.0
    steer_rate = 0.0
    turn_target = 0.0
    turn_left = 0.0
    coolant = 88.0 + rng.normal(0, 0.5)
    oil = 92.0 + rng.normal(0, 0.5)
    trans = 78.0 + rng.normal(0, 0.5)
    blink_phase = 0.0

    noise = rng.normal(0.0, 1.0, size=(n, 6))
    for i in range(n):
        seg_left -= dt
        if seg_left <= 0:
            target = float(rng.choice(TARGET_SPEEDS, p=TARGET_PROBS))
            seg_left = rng.uniform(8.0, 30.0)
            if target <= 35.0 and rng.random() < 0.5:
                turn_target = rng.choice([-1.0, 1.0]) * rng.uniform(90.0, 360.0)
                turn_left = rng.uniform(2.0, 5.0)

        err = target - speed
        if err > 1.0:
            a_cmd = min(0.12 * err, 2.5)
        elif err < -1.0:
            a_cmd = max(0.25 * err, -5.0)
        else:
            a_cmd = 0.0
        accel += (a_cmd - accel) * dt / 0.5
        speed = max(0.0, speed + accel * 3.6 * dt + 0.002 * noise[i, 0])
        if speed == 0.0 and accel < 0:
            accel = 0.0

        gear = _gear_for(speed, gear)
        wheel_rpm = (speed / 3.6) / (2 * math.pi * WHEEL_RADIUS_M) * 60.0
        rpm_target = max(IDLE_RPM, wheel_rpm * GEAR_RATIOS[gear - 1] * FINAL_DRIVE)
        rpm += (rpm_target - rpm) * dt / 0.2
        rpm_out = rpm + 8.0 * noise[i, 1]

        if accel > 0.05:
            thr_target = 12.0 + 22.0 * accel + 0.15 * speed
        elif speed > 1.0 and accel > -0.3:
            thr_target = 6.0 + 0.15 * speed
        else:
            thr_target = 0.0
        throttle += (min(thr_target, 100.0) - throttle) * dt / 0.15
        load = min(100.0, 18.0 + 0.8 * throttle + 0.004 * max(rpm - IDLE_RPM, 0.0))

        if accel < -0.3:
            brake = min(150.0, -accel * 25.0)
        elif speed < 0.5 and target == 0.0:
            brake = 15.0
        else:
            brake = 0.0

        # Steering: Ornstein-Uhlenbeck wander plus occasional low-speed turns.
        max_steer = 450.0 if speed < 20 else (90.0 if speed < 60 else 30.0)
        if turn_left > 0:
            turn_left -= dt
            aim = turn_target if turn_left > 1.0 else 0.0
        else:
            aim = 0.0
        steer += (aim - steer) * dt / 0.8 + 4.0 * math.sqrt(dt) * noise[i, 2]
        steer = max(-max_steer, min(max_steer, steer))
        steer_rate += ((steer - prev_steer) / dt - steer_rate) * dt / 0.05
        prev_steer = steer

        coolant += (90.0 - coolant) * dt / 120.0 + 0.002 * noise[i, 3]
        oil += (95.0 - oil) * dt / 200.0 + 0.002 * noise[i, 4]
        trans += (80.0 + 0.05 * speed - trans) * dt / 150.0

        diff = 0.0015 * steer * speed / 100.0
        wheel_noise = 0.05 * noise[i, 5]

        turn = 0.0
        if abs(steer) > 60.0:
            blink_phase = (blink_phase + dt * 1.5) % 1.0
            turn = (1.0 if steer > 0 else 2.0) if blink_phase < 0.5 else 0.0
        else:
            blink_phase = 0.0

        out["speed_kph"][i] = speed
        out["rpm"][i] = max(0.0, rpm_out)
        out["throttle_pct"][i] = max(0.0, throttle)
        out["engine_load_pct"][i] = load
        out["brake_bar"][i] = brake
        out["brake_on"][i] = 1.0 if brake > 0.5 else 0.0
        out["steer_deg"][i] = steer
        out["steer_rate"][i] = max(-1000.0, min(1000.0, steer_rate))
        out["gear"][i] = gear
        out["trans_temp_c"][i] = trans
        out["coolant_c"][i] = coolant
        out["oil_c"][i] = oil
        out["intake_c"][i] = 25.0 + 0.03 * speed
        out["wheel_fl"][i] = max(0.0, speed + diff + wheel_noise)
        out["wheel_fr"][i] = max(0.0, speed - diff + wheel_noise)
        out["wheel_rl"][i] = max(0.0, speed + 0.5 * diff + wheel_noise)
        out["wheel_rr"][i] = max(0.0, speed - 0.5 * diff + wheel_noise)
        out["battery_v"][i] = 14.1 + 0.03 * noise[i, 3]
        out["battery_a"][i] = 22.0 + 0.05 * throttle + 0.4 * noise[i, 4]
        out["lights"][i] = 1.0
        out["turn_signal"][i] = turn

    return VehicleTrace(dt=dt, signals=out)
