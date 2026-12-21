# Robotic Hand Gesture Emulator

A 5-DOF robotic hand that copies the finger movements of a human hand in real time. A webcam watches the operator's hand, a Python program turns the hand into five finger angles, a MATLAB/Simulink model animates a virtual hand and forwards the angles over Wi-Fi, and a Raspberry Pi 5 drives five servo motors that bend the fingers of a physical hand.

Course project for **Robotics System Programming**, Faculty of Engineering, Helwan National University (Division A, 2026-2027).

## How it works

```
webcam
  -> robotic_hand_vision.py     OpenCV + MediaPipe, 21 hand landmarks
  -> 5 finger flexion angles    smoothing, calibration, pinch assist
  -> UDP :5005
  -> Robotic_Hand.slx           MATLAB/Simulink + Simscape Multibody
                                filters and maps to servo angles,
                                animates a 3-link-per-finger hand
  -> UDP :5006 over Wi-Fi
  -> robotic_hand_controller.py Raspberry Pi 5, packet validation,
                                angle limits, 50 Hz PWM
  -> 5x SG90 servos             nylon-line tendons bend the physical hand
```

## Repository contents

| File | What it is |
| --- | --- |
| `robotic_hand_vision.py` | Hand tracking and angle extraction (MediaPipe, OpenCV, NumPy). Sends servo angles to MATLAB over UDP. |
| `robotic_hand_controller.py` | Raspberry Pi 5 receiver. Turns UDP packets into PWM on five GPIO pins. |
| `Robotic_Hand.slx` | Simulink model with the Simscape Multibody hand, the angle mapping and the UDP send/receive blocks. |
| `Robotic Hand Gesture Emulator Project Report.pdf` | Full project report: architecture, vision algorithm, Simscape model, electrical design, Pi software, test procedures. |

## Hardware

- Raspberry Pi 5 (RP1 I/O controller), Debian 13, Python 3.13
- 5x SG90 micro servos, 50 Hz PWM
- Hand frame built from cardboard, plastic straws and connecting wire, with nylon line as tendons
- 2x 3.7 V Li-ion cells through a protection circuit and a regulated 5 V supply, common ground with the Pi

### GPIO mapping

| Finger | BCM GPIO | PWM source |
| --- | --- | --- |
| Thumb | 12 | RP1 hardware PWM (sysfs) |
| Index | 13 | RP1 hardware PWM (sysfs) |
| Middle | 18 | RP1 hardware PWM (sysfs) |
| Ring | 19 | RP1 hardware PWM (sysfs) |
| Little | 20 | `lgpio.tx_servo` (software timed, may jitter slightly) |

RP1 exposes only four hardware PWM channels, so the fifth servo is driven in software.

## Running it

### 1. Vision side (host computer with a webcam)

```bash
pip install mediapipe opencv-python numpy
python robotic_hand_vision.py            # live webcam
python robotic_hand_vision.py image hand.jpg   # one photo
python robotic_hand_vision.py receive    # UDP test receiver, no MATLAB needed
```

Keys: `q` / `Esc` quit, `o` calibrate an open hand, `c` calibrate a closed fist. Calibration is stored in `calibration.json` next to the script. The MediaPipe hand model (`hand_landmarker.task`) is downloaded on first run.

### 2. Simulation (MATLAB/Simulink)

Open `Robotic_Hand.slx`, start the model, then start the vision script. The model listens on UDP port 5005, animates the virtual hand, and forwards servo angles to the Raspberry Pi on port 5006.

### 3. Raspberry Pi (physical hand)

```bash
sudo ./venv/bin/python robotic_hand_controller.py        # listen for UDP packets
sudo ./venv/bin/python robotic_hand_controller.py test   # sweep every servo 0 -> 90 -> 180 -> 90
```

Root is needed for sysfs PWM and `pinctrl`. Packet format is five comma-separated angles in degrees, `"90,45,60,30,75"` for thumb, index, middle, ring, little.

### Servo tuning

The pulse range has to match the servo or the finger will not reach the angle that was sent. The defaults are 500-2400 us per servo for the full ~180 degrees. Use `test` mode, compare the real finger position with the commanded angle, and adjust `MIN_PULSE_US` / `MAX_PULSE_US` per servo until 0 and 180 match. A range that is too wide makes the servo buzz against its mechanical stop.

## Status

The report separates what was built from what was proposed, and leaves unmeasured result fields blank. The vision pipeline, the Simulink/Simscape model, the Pi receiver and the physical hand are implemented; the electrical measurements and the formal test tables in Chapter 8 are still to be completed.

## Team

Daniel Osama, Elia Ehab, Bishoy Khier, Ahmed Mohamed Ahmed Ragheb, Ibrahim Saeed.

Supervisor: Dr. Rasha Fathy Aly.

## References

See the References chapter of the project report for the MediaPipe, Simscape Multibody, Raspberry Pi PWM and SG90 datasheet sources.
