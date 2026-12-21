# robotic_hand_vision.py  (simplified)
# Real hand only:  webcam -> MediaPipe (21 landmarks) -> finger flexion angles -> smoothing
#                  -> normalization -> servo angles 23-165 -> UDP packet "90,45,120,60,90" -> MATLAB
# (Printed hands are handled by printed_hand_fingers.py, see robotic_hand_combined.py.)
#
# Webcam:             python robotic_hand_vision.py
# One photo:          python robotic_hand_vision.py image hand.jpg
# UDP test receiver:  python robotic_hand_vision.py receive
#
# Keys:  q / ESC = quit,  o = calibrate open hand,  c = calibrate closed fist
# Install:  pip install mediapipe opencv-python numpy

import json
import os
import socket
import sys
import threading
import time
import urllib.request
from collections import deque

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# =====================================================================
# SETTINGS
# =====================================================================
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
MIRROR_VIEW = True           # flip the image like a mirror
MAX_BAD_FRAMES = 30          # stop after this many failed camera reads in a row

DETECTION_CONFIDENCE = 0.6   # higher = fewer false hands, lower = the hand is lost less
CONFIRM_FRAMES = 3           # a new hand is used after it was seen this many frames in a row
KEEP_MISSES = 3              # an accepted hand survives this many missed frames

FINGER_NAMES = ["Thumb", "Index", "Middle", "Ring", "Little"]
# wrist, base joint, two middle joints, tip of every finger
FINGER_LANDMARKS = [[0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [0, 9, 10, 11, 12],
                    [0, 13, 14, 15, 16], [0, 17, 18, 19, 20]]

# Total flexion (degrees) of each finger when fully open / closed. Starting estimates only:
# press 'o' (open hand) and 'c' (closed fist) to measure your own hand.
DEFAULT_OPEN = [30, 20, 20, 20, 20]
DEFAULT_CLOSED = [130, 220, 220, 220, 220]
CALIBRATION_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calibration.json")

SERVO_MIN = 23               # open finger
SERVO_MAX = 165              # closed finger
INVERT = [False] * 5         # True for a finger whose servo is mounted the other way round

# Pinch assist: when thumb tip and index tip touch, force thumb + index fully closed.
# Distance is divided by palm size (wrist -> middle base), so it works at any camera distance.
PINCH_ASSIST = True
PINCH_TOUCH = 0.30           # ratio at/below this = fully closed (tips touching)
PINCH_FAR = 0.80             # ratio at/above this = no pinch effect

SMOOTHING_WINDOW = 5         # moving average over the last N frames (1 = off)
HOLD_FRAMES = 5              # keep the last angles for this many lost frames
SAFE_ANGLES = [SERVO_MIN] * 5    # sent when no hand is detected: open hand

UDP_IP = "127.0.0.1"
UDP_PORT = 5005
SEND_RATE_HZ = 30

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")

HAND_CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
                    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
                    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]

GREEN, RED, WHITE, YELLOW = (0, 200, 0), (0, 0, 255), (255, 255, 255), (0, 255, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX


# =====================================================================
# 1) HAND DETECTION (MediaPipe)
# =====================================================================
def download_model_if_needed():
    if os.path.exists(MODEL_PATH):
        return
    print("Downloading the hand model (only the first time)...")
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    except Exception as e:
        if os.path.exists(MODEL_PATH):
            os.remove(MODEL_PATH)
        print("ERROR: could not download the model:", e)
        print("Download it by hand and put it next to this script:", MODEL_URL)
        sys.exit(1)


class HandDetector:
    """One MediaPipe hand landmarker. video=True tracks the hand between frames (webcam);
    video=False looks at every image from scratch (photo)."""

    def __init__(self, video=True):
        download_model_if_needed()
        self.video = video
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE,
            num_hands=1,
            min_hand_detection_confidence=DETECTION_CONFIDENCE,
            min_hand_presence_confidence=DETECTION_CONFIDENCE,
            min_tracking_confidence=DETECTION_CONFIDENCE)
        self.landmarker = vision.HandLandmarker.create_from_options(options)
        self.mirrored = False        # True when the image given to MediaPipe was flipped
        self.frame_no = 0
        self.streak = 0              # frames in a row with a hand
        self.misses = 0              # frames in a row without one
        self.clear()

    def clear(self):
        self.image_points = None     # 21 (x, y) between 0 and 1 (for drawing)
        self.world_points = None     # 21 (x, y, z) in metres (for the angles)
        self.label = ""              # "Left" / "Right" as MediaPipe says it

    def detect(self, frame):
        """Run MediaPipe on one BGR image. True if a hand was found."""
        self.clear()
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        if self.video:
            self.frame_no += 1
            result = self.landmarker.detect_for_video(image, self.frame_no * 33)   # time stamp in ms
        else:
            result = self.landmarker.detect(image)
        if not (result.hand_landmarks and result.hand_world_landmarks):
            return False
        self.image_points = [(lm.x, lm.y) for lm in result.hand_landmarks[0]]
        self.world_points = np.array([[lm.x, lm.y, lm.z] for lm in result.hand_world_landmarks[0]])
        if result.handedness:
            self.label = result.handedness[0][0].category_name
        return True

    def find_hand(self, frame):
        """Webcam: a new hand is accepted after CONFIRM_FRAMES frames in a row, so a face or a lamp
        that looks like a hand for a moment is ignored. Short drops do not lose the hand."""
        found = self.detect(frame)
        if found:
            self.streak += 1
            self.misses = 0
        else:
            self.misses += 1
            if self.misses > KEEP_MISSES:
                self.streak = 0
        if found and self.streak >= CONFIRM_FRAMES:
            return True
        self.clear()
        return False

    def hand_name(self):
        """Real hand. A mirrored image shows a left hand as a right hand, so swap it back."""
        if self.label == "" or not self.mirrored:
            return self.label
        return "Left" if self.label == "Right" else "Right"

    def draw(self, frame):
        if self.image_points is None:
            return
        height, width = frame.shape[:2]
        pixels = [(int(x * width), int(y * height)) for x, y in self.image_points]
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, pixels[a], pixels[b], WHITE, 2)
        for p in pixels:
            cv2.circle(frame, p, 4, RED, -1)

    def close(self):
        self.landmarker.close()


# =====================================================================
# 2) ANGLES
# =====================================================================
def angle_between(v1, v2):
    """Angle in degrees between two vectors (0 = same direction = straight finger)."""
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 == 0 or n2 == 0:
        return 0.0
    return float(np.degrees(np.arccos(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))))


def finger_flexion(p):
    """Total bend of one finger = sum of the bends at its 3 joints (3D world landmarks, so camera
    distance and hand size do not matter). p = 5 points: wrist, base, joint1, joint2, tip."""
    return sum(angle_between(p[i] - p[i - 1], p[i + 1] - p[i]) for i in range(1, 4))


class AngleCalculator:
    def __init__(self):
        self.history = [deque(maxlen=SMOOTHING_WINDOW) for _ in range(5)]
        self.flexions = None
        self.pinch = 0.0
        self.pinch_history = deque(maxlen=SMOOTHING_WINDOW)
        self.open_angles = list(DEFAULT_OPEN)
        self.closed_angles = list(DEFAULT_CLOSED)
        self.load_calibration()

    def raw_flexion(self, points):
        return [finger_flexion(points[chain]) for chain in FINGER_LANDMARKS]

    def update(self, points):
        """Flexion of the 5 fingers + moving average over the last N frames."""
        for h, value in zip(self.history, self.raw_flexion(points)):
            h.append(value)
        self.flexions = [sum(h) / len(h) for h in self.history]
        self.pinch_history.append(self.raw_pinch(points))
        self.pinch = sum(self.pinch_history) / len(self.pinch_history)
        return self.flexions

    def raw_pinch(self, points):
        """0 = thumb and index tips far apart, 1 = tips touching."""
        if not PINCH_ASSIST:
            return 0.0
        palm = np.linalg.norm(points[9] - points[0])
        if palm == 0:
            return 0.0
        ratio = np.linalg.norm(points[4] - points[8]) / palm
        return float(min(max((PINCH_FAR - ratio) / (PINCH_FAR - PINCH_TOUCH), 0.0), 1.0))

    def reset(self):
        for h in self.history:
            h.clear()
        self.pinch_history.clear()
        self.pinch = 0.0
        self.flexions = None

    def to_servo(self, flexions, pinch=0.0):
        """Flexion -> servo angle SERVO_MIN (open) .. SERVO_MAX (closed)."""
        servo = []
        for i in range(5):
            span = self.closed_angles[i] - self.open_angles[i]
            norm = (flexions[i] - self.open_angles[i]) / span if span != 0 else 0.0
            norm = min(max(norm, 0.0), 1.0)
            if i in (0, 1):                       # thumb and index follow the pinch
                norm = max(norm, pinch)
            if INVERT[i]:
                norm = 1.0 - norm
            servo.append(int(round(SERVO_MIN + norm * (SERVO_MAX - SERVO_MIN))))
        return servo

    def calibrate(self, which):
        """which = 'open' or 'closed': the current flexion becomes that end point."""
        if which == "open":
            self.open_angles = list(self.flexions)
        else:
            self.closed_angles = list(self.flexions)
        try:
            with open(CALIBRATION_PATH, "w") as f:
                json.dump({"open": self.open_angles, "closed": self.closed_angles}, f)
        except OSError:
            print("Could not save the calibration file")
        for i in range(5):
            if abs(self.closed_angles[i] - self.open_angles[i]) < 30:
                return which + " saved, but " + FINGER_NAMES[i] + " range is small. Redo both."
        return which + " saved"

    def load_calibration(self):
        if not os.path.exists(CALIBRATION_PATH):
            return
        try:
            with open(CALIBRATION_PATH) as f:
                data = json.load(f)
            if len(data["open"]) == 5 and len(data["closed"]) == 5:
                self.open_angles, self.closed_angles = data["open"], data["closed"]
                print("Calibration loaded from calibration.json")
        except (OSError, ValueError, KeyError):
            print("Could not read the calibration file, using default values")


# =====================================================================
# 3) UDP
# =====================================================================
def make_packet(angles):
    """[90, 45, 120, 60, 90] -> '90,45,120,60,90'"""
    return ",".join(str(int(a)) for a in angles)


class UdpSender:
    """Sends the newest angles SEND_RATE_HZ times per second from its own thread,
    so the rate stays steady even if the camera is slow."""

    def __init__(self):
        self.address = (UDP_IP, UDP_PORT)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.angles = list(SAFE_ANGLES)
        self.lock = threading.Lock()
        self.running = False
        self.thread = None
        self.packets_sent = 0
        self.error_count = 0
        self.rate = 0.0

    def set_angles(self, angles):
        with self.lock:
            self.angles = list(angles)

    def send_once(self, angles):
        try:
            self.sock.sendto(make_packet(angles).encode("ascii"), self.address)
            self.packets_sent += 1
            return True
        except OSError as e:
            self.error_count += 1
            if self.error_count == 1:
                print("UDP send error (the program keeps running):", e)
            return False

    def _loop(self):
        period = 1.0 / SEND_RATE_HZ
        next_time = window_start = time.perf_counter()
        count = 0
        while self.running:
            with self.lock:
                angles = list(self.angles)
            if self.send_once(angles):
                count += 1
            now = time.perf_counter()
            if now - window_start >= 1.0:
                self.rate = count / (now - window_start)
                count, window_start = 0, now
            next_time += period
            wait = next_time - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
            else:
                next_time = time.perf_counter()        # late: do not send a burst

    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        if self.thread is not None:
            self.thread.join(timeout=1.0)
        self.send_once(SAFE_ANGLES)
        self.sock.close()


def receiver_mode():
    """UDP receiver to test the sender WITHOUT MATLAB:  python robotic_hand_vision.py receive"""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((UDP_IP, UDP_PORT))
    sock.settimeout(1.0)
    print("Listening on", UDP_IP, "port", UDP_PORT, "- press Ctrl+C to stop")
    total = count = 0
    rate, window_start = 0.0, time.time()
    try:
        while True:
            try:
                data, _ = sock.recvfrom(1024)
            except socket.timeout:
                print("\rNo packets received in the last second...            ", end="")
                continue
            total += 1
            count += 1
            now = time.time()
            if now - window_start >= 1.0:
                rate, count, window_start = count / (now - window_start), 0, now
            print("\rPacket: %-20s | rate: %.1f Hz | total: %d   " % (data.decode("ascii", "replace").strip(), rate, total), end="")
    except KeyboardInterrupt:
        print("\nStopped. Received", total, "packets.")
    finally:
        sock.close()


# =====================================================================
# 4) SCREEN
# =====================================================================
def draw_interface(frame, detector, hand_found, flexions, servo_angles, fps, udp_rate, message):
    height = frame.shape[0]
    cv2.rectangle(frame, (10, 10), (355, 250), (30, 30, 30), -1)
    if hand_found:
        cv2.putText(frame, "Hand: DETECTED (" + detector.hand_name() + ")", (20, 32), FONT, 0.55, GREEN, 2)
    else:
        cv2.putText(frame, "Hand: NOT FOUND - safe angles", (20, 32), FONT, 0.55, RED, 2)
    cv2.putText(frame, "FPS: %.1f   UDP: %.1f Hz" % (fps, udp_rate), (20, 60), FONT, 0.55, WHITE, 1)
    cv2.putText(frame, "Finger", (20, 90), FONT, 0.5, YELLOW, 1)
    cv2.putText(frame, "Flex", (115, 90), FONT, 0.5, YELLOW, 1)
    cv2.putText(frame, "Servo", (190, 90), FONT, 0.5, YELLOW, 1)
    for i in range(5):
        y = 118 + i * 26
        cv2.putText(frame, FINGER_NAMES[i], (20, y), FONT, 0.5, WHITE, 1)
        cv2.putText(frame, "%d deg" % round(flexions[i]) if flexions is not None else "--", (115, y), FONT, 0.5, WHITE, 1)
        cv2.putText(frame, str(servo_angles[i]), (190, y), FONT, 0.5, WHITE, 1)
        fraction = min(max((servo_angles[i] - SERVO_MIN) / (SERVO_MAX - SERVO_MIN), 0.0), 1.0)
        cv2.rectangle(frame, (245, y - 12), (345, y), WHITE, 1)
        cv2.rectangle(frame, (245, y - 12), (245 + int(100 * fraction), y), GREEN, -1)
    if message:
        cv2.putText(frame, message, (10, height - 35), FONT, 0.55, YELLOW, 2)
    cv2.putText(frame, "q/ESC = quit   o = calibrate open hand   c = calibrate closed fist",
                (10, height - 12), FONT, 0.45, WHITE, 1)


# =====================================================================
# 5) PHOTO MODE + CAMERA MODE
# =====================================================================
def image_mode(path):
    """python robotic_hand_vision.py image hand.jpg : angles of the hand in ONE photo."""
    img = cv2.imread(path)
    if img is None:
        print("ERROR: cannot read the image:", path)
        return
    detector = HandDetector(video=False)
    try:
        if not detector.detect(img):
            print("No hand found in this picture.")
            return
        calc = AngleCalculator()
        flexions = calc.raw_flexion(detector.world_points)
        servo = calc.to_servo(flexions, calc.raw_pinch(detector.world_points))
        print("Hand:", detector.label)
        for i in range(5):
            print("  %-7s flexion %6.1f deg  ->  servo %3d" % (FINGER_NAMES[i], flexions[i], servo[i]))
        print("UDP packet:", make_packet(servo), "->", UDP_IP, UDP_PORT)
        sender = UdpSender()
        sender.send_once(servo)
        sender.sock.close()
        detector.draw(img)
        cv2.putText(img, make_packet(servo), (10, 30), FONT, 0.8, GREEN, 2)
        out = os.path.splitext(path)[0] + "_result.jpg"
        cv2.imwrite(out, img)
        print("Result picture saved as", out)
        try:
            cv2.imshow("Picture result (press any key)", img)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        except cv2.error:
            pass
    finally:
        detector.close()


def main():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("ERROR: cannot open the camera with index", CAMERA_INDEX)
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    detector = HandDetector()
    detector.mirrored = MIRROR_VIEW
    calc = AngleCalculator()
    sender = UdpSender()
    sender.start()
    print("Sending UDP to", UDP_IP, "port", UDP_PORT, "at", SEND_RATE_HZ, "Hz. Press q or ESC to quit.")

    last_servo = list(SAFE_ANGLES)
    lost_frames = bad_frames = 0
    message, message_until = "", 0
    fps, frame_count, fps_time = 0.0, 0, time.time()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                bad_frames += 1
                sender.set_angles(SAFE_ANGLES)
                if bad_frames > MAX_BAD_FRAMES:
                    print("ERROR: the camera stopped giving frames. Closing.")
                    break
                time.sleep(0.02)
                continue
            bad_frames = 0
            if MIRROR_VIEW:
                frame = cv2.flip(frame, 1)

            hand_found = detector.find_hand(frame)
            flexions = None
            if hand_found:
                lost_frames = 0
                flexions = calc.update(detector.world_points)
                last_servo = calc.to_servo(flexions, calc.pinch)
            else:
                lost_frames += 1
                if lost_frames > HOLD_FRAMES:          # really gone: safe angles
                    last_servo = list(SAFE_ANGLES)
                    calc.reset()
            sender.set_angles(last_servo)

            now = time.time()
            frame_count += 1
            if now - fps_time >= 1.0:
                fps, frame_count, fps_time = frame_count / (now - fps_time), 0, now

            detector.draw(frame)
            draw_interface(frame, detector, hand_found, flexions, last_servo, fps, sender.rate,
                           message if now < message_until else "")
            cv2.imshow("Robotic Hand Vision", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                break
            if key in (ord('o'), ord('c')):
                if calc.flexions is None or not hand_found:
                    message = "Show your hand to the camera first"
                else:
                    message = calc.calibrate("open" if key == ord('o') else "closed")
                message_until = time.time() + 3
    except KeyboardInterrupt:
        print("Stopped with Ctrl+C")
    finally:
        sender.stop()
        detector.close()
        cap.release()
        cv2.destroyAllWindows()
        print("Closed. Packets sent:", sender.packets_sent, "| UDP errors:", sender.error_count)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "receive":
        receiver_mode()
    elif len(sys.argv) > 2 and sys.argv[1] == "image":
        image_mode(sys.argv[2])
    else:
        main()