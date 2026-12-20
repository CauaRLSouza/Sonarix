
import math
import time
import joblib
import numpy as np

from pathlib import Path
from collections import deque
from train_flicks import extract_features

BASE_DIR = Path(__file__).resolve().parent


class NavigationGestures:
    def __init__(self):
        self.model = joblib.load(BASE_DIR / "models" / "flick_classifier.joblib")

        self.sequence_length = 30
        self.window_duration = 1.5
        self.prediction_interval = 0.08
        self.confidence_threshold = 0.65
        self.neutral_threshold = 0.55
        self.neutral_hold = 0.25

        self.hold_time = 0.7
        self.open_hold = 0.25
        self.cooldown = 0.35

        self.play_open_hold = 0.6
        self.play_fist_hold = 0.2
        self.play_transition_time = 0.4

        self.ok_hold = 0.7
        self.ok_threshold = 0.25
        self.ok_release_threshold = 0.40

        self.directions = {
            "LEFT": "SWIPE_LEFT",
            "RIGHT": "SWIPE_RIGHT",
            "UP": "SWIPE_UP",
            "DOWN": "SWIPE_DOWN"
        }

        self.reset()

    def reset(self):
        self.buffer = deque()
        self.last_prediction = 0
        self.last_seen = None
        self.last_action = float("-inf")

        self.prediction = "OTHER"
        self.confidence = 0.0
        self.flick_state = "WAIT_NEUTRAL"
        self.neutral_since = None
        self.candidate = None
        self.candidate_count = 0

        self.back_start = None
        self.back_triggered = False
        self.ok_start = None
        self.ok_triggered = False

        self.clear_play()
        self.debug = "Aguardando gesto"

    def clear_play(self):
        self.open_since = None
        self.fist_armed = False
        self.transition_start = None
        self.play_fist_since = None

    def clear_flick(self):
        self.buffer.clear()
        self.flick_state = "WAIT_NEUTRAL"
        self.neutral_since = None
        self.candidate = None
        self.candidate_count = 0
        self.prediction = "OTHER"
        self.confidence = 0.0

    def distance(self, a, b):
        return math.sqrt((a.x - b.x)**2 + (a.y - b.y)**2 + (a.z - b.z)**2)

    def finger_extended(self, hand, tip, pip):
        return self.distance(hand[tip], hand[0]) > self.distance(hand[pip], hand[0]) * 1.15

    def finger_states(self, hand):
        return tuple(self.finger_extended(hand, tip, tip - 2) for tip in (8, 12, 16, 20))

    def fingers_separated(self, hand):
        palm_size = max(self.distance(hand[0], hand[9]), 0.0001)
        separation = math.hypot(hand[8].x - hand[12].x, hand[8].y - hand[12].y)
        return separation / palm_size > 0.45

    def finger_vector(self, hand):
        x = ((hand[8].x - hand[5].x) + (hand[12].x - hand[9].x)) / 2
        y = ((hand[8].y - hand[5].y) + (hand[12].y - hand[9].y)) / 2
        z = ((hand[8].z - hand[5].z) + (hand[12].z - hand[9].z)) / 2

        length = max(math.sqrt(x*x + y*y + z*z), 0.0001)
        return -x / length, y / length, z / length

    def emit(self, action, now):
        if now - self.last_action < self.cooldown:
            return None

        self.last_action = now
        return action

    def normalize_hand(self, hand):
        points = np.array([[p.x, p.y, p.z] for p in hand], dtype=np.float32)

        points[:, 0] *= -1
        points[:, 1] *= 480 / 640
        points -= points[0].copy()

        scale = np.linalg.norm(points[9])

        if scale < 0.0001:
            return None

        points /= scale
        return points.flatten()

    def resample_buffer(self):
        timestamps = np.asarray([sample[0] for sample in self.buffer], dtype=np.float64)
        sequence = np.asarray([sample[1] for sample in self.buffer], dtype=np.float32)

        new_times = np.linspace(
            timestamps[-1] - self.window_duration,
            timestamps[-1],
            self.sequence_length
        )

        output = np.zeros((self.sequence_length, 63), dtype=np.float32)

        for column in range(63):
            output[:, column] = np.interp(new_times, timestamps, sequence[:, column])

        return output

    def predict_gesture(self):
        features = extract_features(self.resample_buffer()).reshape(1, -1)
        probabilities = self.model.predict_proba(features)[0]
        index = np.argmax(probabilities)

        self.prediction = str(self.model.classes_[index])
        self.confidence = float(probabilities[index])

    def update_flick(self, hand, now):
        features = self.normalize_hand(hand)

        if features is None:
            return None

        self.buffer.append((now, features))
        cutoff = now - self.window_duration

        while len(self.buffer) > 2 and self.buffer[1][0] <= cutoff:
            self.buffer.popleft()

        duration = self.buffer[-1][0] - self.buffer[0][0]

        if duration < self.window_duration or len(self.buffer) < 8:
            return None

        if now - self.last_prediction < self.prediction_interval:
            return None

        self.last_prediction = now
        self.predict_gesture()

        if self.prediction == "NEUTRAL" and self.confidence >= self.neutral_threshold:
            if self.neutral_since is None:
                self.neutral_since = now

            if now - self.neutral_since >= self.neutral_hold:
                self.flick_state = "READY"

            self.candidate = None
            self.candidate_count = 0

        else:
            self.neutral_since = None

            if (
                self.flick_state == "READY"
                and self.prediction in self.directions
                and self.confidence >= self.confidence_threshold
            ):
                if self.candidate == self.prediction:
                    self.candidate_count += 1
                else:
                    self.candidate = self.prediction
                    self.candidate_count = 1

                if self.candidate_count >= 2:
                    action = self.emit(self.directions[self.prediction], now)

                    if action:
                        self.flick_state = "LOCKED"
                        self.candidate = None
                        self.candidate_count = 0
                        self.back_start = None
                        self.open_since = None
                        self.fist_armed = False
                        self.transition_start = None
                        return action

            else:
                self.candidate = None
                self.candidate_count = 0

        return None

    def is_ok(self, hand, fingers):
        _, middle, ring, pinky = fingers

        palm_size = max(self.distance(hand[0], hand[9]), 0.0001)
        pinch = self.distance(hand[4], hand[8]) / palm_size

        threshold = (
            self.ok_release_threshold
            if self.ok_start is not None or self.ok_triggered
            else self.ok_threshold
        )

        return middle and ring and pinky and pinch < threshold

    def update_ok(self, now):
        self.clear_flick()
        self.clear_play()
        self.back_start = None
        self.back_triggered = False

        if self.ok_start is None:
            self.ok_start = now

        elapsed = now - self.ok_start
        progress = min(1.0, elapsed / self.ok_hold)

        self.debug = f"OK | {progress:.0%}"

        if elapsed >= self.ok_hold and not self.ok_triggered:
            action = self.emit("TOGGLE_OVERLAY", now)

            if action:
                self.ok_triggered = True
                self.debug = "Instrumento visual alternado"
                return action

        return None

    def update(self, hand, enabled=True, allow_ok=False):
        if not enabled:
            self.reset()
            self.debug = "Gestos bloqueados"
            return None

        now = time.monotonic()

        if hand is None:
            self.back_start = None
            self.back_triggered = False
            self.ok_start = None
            self.clear_play()

            if self.last_seen is None or now - self.last_seen > 0.35:
                self.reset()

            self.debug = "Nenhuma mão detectada"
            return None

        if self.last_seen is not None and now - self.last_seen > 0.35:
            self.reset()

        self.last_seen = now

        fingers = self.finger_states(hand)
        index, middle, ring, pinky = fingers
        _, y, z = self.finger_vector(hand)
        frontal = abs(z) < 0.45

        if allow_ok and self.is_ok(hand, fingers):
            return self.update_ok(now)

        self.ok_start = None
        self.ok_triggered = False

        victory = (
            index and middle and not ring and not pinky
            and frontal and self.fingers_separated(hand) and y < -0.5
        )

        open_palm = all(fingers) and frontal
        fist = not any(fingers)

        action = self.update_flick(hand, now)
        self.debug = f"{self.prediction} {self.confidence:.0%} | {self.flick_state}"

        if action:
            return action

        if victory:
            self.fist_armed = False
            self.open_since = None
            self.transition_start = None

            if self.back_start is None:
                self.back_start = now

            if (
                now - self.back_start >= self.hold_time
                and not self.back_triggered
                and self.flick_state != "LOCKED"
                and self.prediction not in self.directions
            ):
                action = self.emit("BACK", now)

                if action:
                    self.back_triggered = True
                    self.clear_flick()
                    return action

        else:
            self.back_start = None
            self.back_triggered = False

        if open_palm:
            self.transition_start = None

            if self.open_since is None:
                self.open_since = now

            if now - self.open_since >= self.open_hold:
                self.fist_armed = True

        else:
            if fist and self.fist_armed:
                self.clear_play()
                action = self.emit("PLAY", now)

                if action:
                    self.clear_flick()
                    return action

            if self.open_since is not None:
                if self.transition_start is None:
                    self.transition_start = now

                if now - self.transition_start > 0.35:
                    self.clear_play()

        return None

    def update_play_only(self, hand):
        if hand is None:
            self.reset()
            self.debug = "Aguardando mão"
            return None

        now = time.monotonic()
        fingers = self.finger_states(hand)
        _, _, z = self.finger_vector(hand)

        open_palm = all(fingers) and abs(z) < 0.45
        fist = not any(fingers)

        self.debug = "Somente Play/Pause"

        if open_palm:
            self.transition_start = None
            self.play_fist_since = None

            if self.open_since is None:
                self.open_since = now

            if now - self.open_since >= self.play_open_hold:
                self.fist_armed = True
                self.debug = "Feche o punho"

            return None

        self.open_since = None

        if not self.fist_armed:
            self.transition_start = None
            self.play_fist_since = None
            return None

        if self.transition_start is None:
            self.transition_start = now

        if not fist:
            self.play_fist_since = None

            if now - self.transition_start > self.play_transition_time:
                self.clear_play()

            return None

        if self.play_fist_since is None:
            if now - self.transition_start > self.play_transition_time:
                self.clear_play()
                return None

            self.play_fist_since = now

        if now - self.play_fist_since >= self.play_fist_hold:
            self.clear_play()
            return self.emit("PLAY", now)

        return None
