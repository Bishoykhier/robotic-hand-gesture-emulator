#!/usr/bin/env python3
"""
Robotic hand controller for Raspberry Pi 5 (RP1), Debian 13, Python 3.13.

UDP (port 5006) -> five servo angles -> PWM.
  GPIO 12, 13, 18, 19 : RP1 hardware PWM via kernel sysfs (jitter-free)
  GPIO 20             : no hardware PWM exists on RP1; uses lgpio.tx_servo
                        (software-timed, may jitter slightly)

Packet format: "thumb,index,middle,ring,little" in degrees, e.g. "90,45,60,30,75"
Empty / whitespace-only datagrams are ignored silently.

Run with root (needed for sysfs PWM and pinctrl):
    sudo ./venv/bin/python robotic_hand_controller.py          # normal mode (listen for UDP)
    sudo ./venv/bin/python robotic_hand_controller.py test     # sweep every servo 0 -> 90 -> 180 -> 90

ANGLE ACCURACY: the servo only turns the angle you send if the pulse range matches the servo.
The old range 1000-2000 us makes an SG90 turn only about 90 degrees. The range below
(500-2400 us) gives the full ~180 degrees. Use "test" mode and tune MIN_PULSE_US / MAX_PULSE_US
per servo until 0 and 180 match the real positions.
"""

import glob
import math
import os
import signal
import socket
import subprocess
import sys
import time

try:
    import lgpio
except ImportError:
    lgpio = None

# ----------------------------- CONFIGURATION -----------------------------
UDP_IP = "0.0.0.0"
UDP_PORT = 5006
ALLOWED_SENDER = None            # e.g. "192.168.1.20" to accept only your laptop
SOCKET_TIMEOUT_S = 0.5
MAX_PACKET_BYTES = 256

FINGERS = ["Thumb", "Index", "Middle", "Ring", "Little"]
SERVO_PINS = [12, 13, 18, 19, 20]                      # BCM numbering
HW_CHANNEL = {12: 0, 13: 1, 18: 2, 19: 3}              # RP1 PWM0 channels
PIN_ALT = {12: "a0", 13: "a0", 18: "a3", 19: "a3"}     # pinctrl alt functions

PWM_FREQUENCY_HZ = 50

# Pulse width for 0 degrees and for 180 degrees, one value per servo
# (thumb, index, middle, ring, little).
#   Too small a range  -> the servo turns LESS than the angle you send  (old 1000-2000 = ~90 deg)
#   Too big a range    -> the servo hits its mechanical stop, buzzes and gets hot
# Typical SG90: 500-2400 us. If a servo stops short of 180, raise its MAX a little (2500 is the
# usual limit). If it buzzes at 0 or 180, move that end in by 50 us.
MIN_PULSE_US = [500.0, 500.0, 500.0, 500.0, 500.0]      # pulse for 0 degrees
MAX_PULSE_US = [2400.0, 2400.0, 2400.0, 2400.0, 2400.0]  # pulse for 180 degrees

# Safety limit: no pulse outside this range is ever written (lgpio.tx_servo only accepts 500-2500)
PULSE_LIMIT_LO_US = 500.0
PULSE_LIMIT_HI_US = 2500.0

START_ANGLES = [90.0, 90.0, 90.0, 90.0, 90.0]
CHANGE_TOLERANCE_DEG = 0.05      # ignore updates smaller than this (try 1.0 if servos twitch)
TEST_PAUSE_S = 1.5               # time to wait at each position in "test" mode
# -------------------------------------------------------------------------

PERIOD_NS = int(1e9 / PWM_FREQUENCY_HZ)
SYSFS_PWM = "/sys/class/pwm"


class ServoError(Exception):
    pass


def _write(path, value):
    with open(path, "w") as f:
        f.write(str(value))


def _find_pwmchip():
    """Locate the RP1 PWM chip (the one exposing 4 channels)."""
    for chip in sorted(glob.glob(os.path.join(SYSFS_PWM, "pwmchip*"))):
        try:
            with open(os.path.join(chip, "npwm")) as f:
                if int(f.read().strip()) == 4:
                    return chip
        except (OSError, ValueError):
            continue
    raise ServoError(
        "No 4-channel PWM chip found in /sys/class/pwm. Add "
        "'dtoverlay=pwm-2chan,pin=12,func=4,pin2=13,func2=4' to "
        "/boot/firmware/config.txt and reboot.")


class HardwarePWMServo:
    def __init__(self, chip, channel, pin):
        self.pin = pin
        self.path = os.path.join(chip, f"pwm{channel}")
        self.chip = chip
        self.channel = channel
        self._enabled = False
        if not os.path.isdir(self.path):
            _write(os.path.join(chip, "export"), channel)
        for _ in range(40):                       # wait for udev permissions
            if os.path.isdir(self.path) and os.access(
                    os.path.join(self.path, "period"), os.W_OK):
                break
            time.sleep(0.05)
        else:
            raise ServoError(f"pwm{channel} not writable (run with sudo).")
        _write(os.path.join(self.path, "enable"), 0)
        _write(os.path.join(self.path, "duty_cycle"), 0)
        _write(os.path.join(self.path, "period"), PERIOD_NS)

    def set_pulse_us(self, us):
        _write(os.path.join(self.path, "duty_cycle"), int(round(us * 1000)))
        if not self._enabled:                     # enable only once, not on every move
            _write(os.path.join(self.path, "enable"), 1)
            self._enabled = True

    def close(self):
        try:
            _write(os.path.join(self.path, "enable"), 0)
            _write(os.path.join(self.chip, "unexport"), self.channel)
        except OSError:
            pass


class LgpioServo:
    def __init__(self, handle, pin):
        self.h = handle
        self.pin = pin
        rc = lgpio.gpio_claim_output(handle, pin, 0)
        if rc < 0:
            raise ServoError(f"lgpio cannot claim GPIO{pin}: {lgpio.error_text(rc)}")

    def set_pulse_us(self, us):
        rc = lgpio.tx_servo(self.h, self.pin, int(round(us)), PWM_FREQUENCY_HZ)
        if rc < 0:
            raise ServoError(f"tx_servo GPIO{self.pin}: {lgpio.error_text(rc)}")

    def close(self):
        try:
            lgpio.tx_servo(self.h, self.pin, 0)
            lgpio.gpio_free(self.h, self.pin)
        except Exception:
            pass


# Module-level state so cleanup() can always reach it
_servos = []
_gpio_handle = None
_sock = None
_last_angles = None


def angle_to_pwm(angle, index):
    """Convert 0-180 degrees to a pulse width in microseconds for servo `index`.
    0 degrees -> MIN_PULSE_US[index], 180 degrees -> MAX_PULSE_US[index], linear in between."""
    lo, hi = MIN_PULSE_US[index], MAX_PULSE_US[index]
    us = lo + (angle / 180.0) * (hi - lo)
    return min(max(us, PULSE_LIMIT_LO_US), PULSE_LIMIT_HI_US)


def move_servos(angles):
    """Write all five angles; skip if nothing changed."""
    global _last_angles
    if _last_angles is not None and all(
            abs(a - b) < CHANGE_TOLERANCE_DEG for a, b in zip(angles, _last_angles)):
        return False
    for i, (servo, angle) in enumerate(zip(_servos, angles)):
        servo.set_pulse_us(angle_to_pwm(angle, i))
    _last_angles = list(angles)
    return True


def initialize_servos():
    global _gpio_handle
    # Route GPIO18/19 (and 12/13) to PWM function; best effort.
    for pin, alt in PIN_ALT.items():
        try:
            subprocess.run(["pinctrl", "set", str(pin), alt],
                           check=True, capture_output=True, timeout=5)
        except (OSError, subprocess.SubprocessError) as e:
            print(f"[warn] pinctrl set {pin} {alt} failed: {e}")

    chip = _find_pwmchip()
    if lgpio is None:
        raise ServoError("lgpio not importable (needed for GPIO20).")
    for chip_no in (4, 0):                        # Pi 5 header GPIO is gpiochip4
        _gpio_handle = lgpio.gpiochip_open(chip_no)
        if _gpio_handle >= 0:
            break
    if _gpio_handle is None or _gpio_handle < 0:
        raise ServoError("Cannot open gpiochip (permissions? run with sudo).")

    for pin in SERVO_PINS:
        if pin in HW_CHANNEL:
            _servos.append(HardwarePWMServo(chip, HW_CHANNEL[pin], pin))
        else:
            _servos.append(LgpioServo(_gpio_handle, pin))

    move_servos([min(180.0, max(0.0, a)) for a in START_ANGLES])
    print(f"[ok] Servos on GPIO {SERVO_PINS} at {PWM_FREQUENCY_HZ} Hz, "
          f"start angles {START_ANGLES}")
    print("[ok] Pulse range per servo (0 deg -> 180 deg): " + ", ".join(
        f"{n} {lo:.0f}-{hi:.0f}us" for n, lo, hi in zip(FINGERS, MIN_PULSE_US, MAX_PULSE_US)))


def initialize_udp():
    global _sock
    _sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    _sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    _sock.bind((UDP_IP, UDP_PORT))
    _sock.settimeout(SOCKET_TIMEOUT_S)
    print(f"[ok] UDP listening on {UDP_IP}:{UDP_PORT}")


def validate_angles(text):
    """Parse 'a,b,c,d,e'. Return list of 5 clamped floats, or None if invalid."""
    parts = text.strip().strip("\x00").split(",")
    if len(parts) != 5:
        return None
    angles = []
    for p in parts:
        try:
            v = float(p.strip())
        except ValueError:
            return None
        if not math.isfinite(v):
            return None
        angles.append(min(180.0, max(0.0, v)))
    return angles


def receive_angles():
    """Block up to the socket timeout. Returns validated angles or None."""
    try:
        data, addr = _sock.recvfrom(MAX_PACKET_BYTES)
    except socket.timeout:
        return None
    except OSError as e:
        print(f"[error] UDP socket error: {e}")
        time.sleep(0.2)
        return None
    if ALLOWED_SENDER and addr[0] != ALLOWED_SENDER:
        print(f"[reject] packet from unexpected sender {addr[0]}")
        return None
    if not data.strip(b"\x00 \r\n\t"):
        return None                      # empty / whitespace-only datagram: ignore silently
    try:
        text = data.decode("ascii")
    except UnicodeDecodeError:
        print("[reject] non-ASCII packet")
        return None
    angles = validate_angles(text)
    if angles is None:
        print(f"[reject] malformed packet: {text!r}")
    return angles


def cleanup():
    global _sock, _gpio_handle
    for s in _servos:
        s.close()
    _servos.clear()
    if _sock is not None:
        try:
            _sock.close()
        except OSError:
            pass
        _sock = None
    if _gpio_handle is not None and _gpio_handle >= 0:
        try:
            lgpio.gpiochip_close(_gpio_handle)
        except Exception:
            pass
        _gpio_handle = None
    print("[ok] Cleanup complete")


def _sigterm(signum, frame):
    raise KeyboardInterrupt


def run_test():
    """Move every servo to 0, 90, 180 and back to 90, so you can check the REAL angle
    (use a protractor or compare with a straight finger / bent finger) and tune
    MIN_PULSE_US / MAX_PULSE_US."""
    print("[test] Sweeping all servos: 0 -> 90 -> 180 -> 90 (Ctrl+C to stop)")
    for angle in (0.0, 90.0, 180.0, 90.0):
        move_servos([angle] * 5)
        pulses = ", ".join(f"{angle_to_pwm(angle, i):.0f}" for i in range(5))
        print(f"[test] all servos at {angle:.0f} deg  (pulse us: {pulses})")
        time.sleep(TEST_PAUSE_S)
    print("[test] Done")


def main():
    signal.signal(signal.SIGTERM, _sigterm)
    test_mode = len(sys.argv) > 1 and sys.argv[1] == "test"
    try:
        initialize_servos()
        if test_mode:
            run_test()
            return 0
        initialize_udp()
        print("[ok] Initialization complete. Waiting for packets (Ctrl+C to stop)")
        while True:
            angles = receive_angles()
            if angles is None:
                continue
            try:
                if move_servos(angles):
                    print("[move] " + ", ".join(
                        f"{n}={a:.1f}" for n, a in zip(FINGERS, angles)))
            except (ServoError, OSError) as e:
                print(f"[error] PWM write failed: {e}")
    except KeyboardInterrupt:
        print("\n[info] Stopping...")
    except (ServoError, OSError) as e:
        print(f"[fatal] {e}")
        return 1
    finally:
        cleanup()
    return 0


if __name__ == "__main__":
    sys.exit(main())
