# Threat model

Scope: the simulated in-vehicle CAN bus in this repository. It is a single
500 kbit/s classical CAN segment with nine ECUs (engine, ABS/vehicle speed,
brake, steering, transmission, wheel speeds, engine temperatures, body,
battery) and one passive IDS node that listens on the bus.

## 1. System and assumptions

```
 ┌────────┐ ┌─────────┐ ┌───────┐ ┌──────────┐        ┌───────────────┐
 │ ENGINE │ │ABS_SPEED│ │ BRAKE │ │ STEERING │  ...   │ IDS (listener)│
 └───┬────┘ └────┬────┘ └───┬───┘ └────┬─────┘        └───────┬───────┘
     │           │          │          │                     │
═════╧═══════════╧══════════╧══════════╧═════════════════════╧═════  CAN bus
                          ▲
                          │  attacker: a compromised ECU, or a device on
                          │  the OBD-II port / telematics unit
```

* **Classical CAN has no sender authentication, integrity or confidentiality.**
  Any node can send any ID, and receivers cannot tell who sent a frame.
* Messages are **broadcast** and **periodic**. Arbitration is by ID: a lower ID
  means higher priority.
* Safety-relevant messages carry an AUTOSAR-E2E-style 4-bit alive counter and an
  8-bit checksum. These protect against random faults, **not** attackers: the
  algorithm is public or easy to reverse-engineer, so an attacker can compute
  valid values. The simulated spoofer does exactly that.
* The attacker is assumed to have **write access to the bus**, from one of:
  * a remotely compromised ECU (for example infotainment or telematics behind a
    weak gateway),
  * a device plugged into the OBD-II port,
  * physical access to the wiring.

  The attacker is assumed to know the message layout (DBC), which is obtainable
  by reverse engineering.
* The IDS is **passive**: it detects and alerts, but does not block. It assumes
  the attacker cannot tamper with the IDS node itself.

## 2. Assets

| Asset | Why it matters |
|---|---|
| A1 Integrity of safety signals (speed, brake, steering, RPM) | Drives ABS, ESC, ADAS and the driver's displays. Falsified values can cause unsafe actuation or mislead the driver. |
| A2 Availability of the bus and of periodic messages | Receivers treat missing messages as faults; starvation can disable functions. |
| A3 Authenticity of the sending ECU | Needed to trust any signal, and absent in classical CAN. |
| A4 IDS integrity and its alert log | Forensics and incident response depend on it. |
| A5 Confidentiality of traffic and the DBC | Lower priority, but leaking it makes attacks A1 and A2 cheaper. |

## 3. Attack surfaces

| Surface | Access gained | Notes |
|---|---|---|
| S1 OBD-II diagnostic port | Direct bus write | Cheap dongles, aftermarket devices |
| S2 Telematics or infotainment ECU | Remote code execution, then a bus write via the gateway | Classic remote entry point for car hacks |
| S3 Compromised or aftermarket ECU on the bus | Any ID, any timing | Insider or supply-chain case |
| S4 Physical wiring | Bus write or cut | Requires physical access |

## 4. STRIDE analysis

| STRIDE | Threat on this bus | Simulated attack | Primary detection layer |
|---|---|---|---|
| **S**poofing | Frames with a legitimate ID but forged values (false speed, phantom braking, fake RPM) | `SpoofAttack` | Timing (extra frames on a periodic ID), rules (DBC range and speed-vs-wheel consistency), ML |
| **T**ampering | Altered payloads; replayed old but valid frames | `ReplayAttack`, `SpoofAttack` | Timing, payload-memory hint for replay, rules consistency |
| **R**epudiation | No sender identity, so nothing proves which node sent a frame | (inherent) | IDS alert log with ID, time and reasons (partial mitigation only) |
| **I**nformation disclosure | Any node can sniff all traffic and learn the DBC | (prerequisite for the other attacks) | Out of scope for an IDS |
| **D**enial of service | Flooding with a dominant ID; bus-off or suppression of one ECU | `FloodAttack`, `SuppressAttack` | Timing (too-fast unknown ID, missing messages), rules (unknown ID), ML (rate features) |
| **E**levation of privilege | Diagnostic-session abuse or fuzzing to find hidden functions | `FuzzAttack` | Rules (whitelist, DLC, checksum, reserved bits), ML |

## 5. Attack-to-detector mapping and residual risk

| Attack | Observable symptom | Residual risk |
|---|---|---|
| Flooding (0x000, 1-4 kHz) | Unknown ID, rate far above any legitimate ID, legitimate IDs go silent | Low: detected within the first frame |
| Fuzzing (random ID/DLC/data) | Unknown IDs, wrong DLC, bad checksum, non-zero reserved bytes | Low-rate fuzzing restricted to known IDs with valid checksums would evade rules |
| Spoofing (smart: valid counter and checksum) | Extra frames on a periodic ID; values inconsistent with related signals | **Medium.** An attacker who first silences the real ECU (bus-off) and then sends at the exact period with plausible values defeats timing and consistency checks. Only authentication (SecOC) closes this. |
| Replay | Extra frames; old payloads; stale values that conflict with related signals | Medium, for the same reason as masquerade |
| Suppression | Missing periodic messages | Low for detection; the IDS cannot restore the function |

Known false-positive source: when an attacker injects into a periodic ID, the
genuine frame closest to the injected one can also look early. The timing layer
compares each frame against the last accepted one to limit this, but frame-level
precision for spoofing and replay stays below 1 (see [results.md](results.md)).

## 6. How message authentication (SecOC) would change this model

AUTOSAR **Secure Onboard Communication (SecOC)** appends a truncated MAC
(typically 24-64 bits, CMAC-AES-128) and a freshness value (a counter or
timestamp) to each protected PDU. Keys are shared per message group.

| Threat | Without SecOC (today) | With SecOC |
|---|---|---|
| Spoofing from a node **without the key** (OBD dongle, compromised infotainment) | Only anomaly detection | **Prevented**: receivers drop frames with a bad MAC |
| Replay | Only anomaly detection | **Prevented** by the freshness value |
| Spoofing from a compromised ECU **that holds the key** | Only anomaly detection | Still possible. The IDS stays necessary, and key isolation per message group limits blast radius. |
| Flooding / DoS / suppression | Only anomaly detection | **Unchanged**: arbitration happens before any MAC check. SecOC adds verification load, and floods of invalid MACs can overload receivers. |
| Fuzzing | Detected by rules | Mostly rejected by receivers; the IDS can still alert on MAC-failure rates |

Consequences for the IDS design:

1. The IDS focus shifts from "is this frame forged?" to **availability**
   (timing and missing messages) and **insider** threats (valid MAC, anomalous
   behaviour). The timing and ML layers remain relevant.
2. **MAC-verification failures become a strong new IDS signal**, cheap and
   low-false-positive. They would be a new rule in `ids/rules.py`.
3. Payload space for MAC and freshness makes 8-byte classical CAN frames tight.
   Many deployments move to CAN FD, which changes the frame-time model in
   `sim/bus.py` and the flooding budget.
4. Key management and the ECU compute budget become new assets and attack
   surfaces to add to this model.
