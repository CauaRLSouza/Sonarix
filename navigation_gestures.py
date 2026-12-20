import math
import time


class NavigationGestures:

    def __init__(self):
        self.hold_time = 0.7
        self.absence_time = 0.15
        self.play_open_hold = 0.6
        self.play_fist_hold = 0.2
        self.play_transition_time = 0.4
        self.stability_threshold = 0.05
        self.thumb_open_threshold = 0.65
        self.thumb_closed_threshold = 0.45
        self.reset()

    def reset(self):
        self.direction_ready = True
        self.absence_since = None
        self.hand_mode = None
        self.cursor_allowed = False
        self.back_start = None
        self.back_triggered = False
        self.ok_start = None
        self.ok_triggered = False
        self.clear_play()
        self.debug = "Aguardando gesto"

    def clear_play(self):
        self.open_since = None
        self.open_position = None
        self.fist_armed = False
        self.transition_start = None
        self.fist_since = None

    def distance(self, a, b):
        return math.sqrt(
            (a.x - b.x) ** 2 +
            (a.y - b.y) ** 2 +
            (a.z - b.z) ** 2
        )

    def finger_states(self, hand):
        return tuple(
            self.distance(hand[t], hand[0])
            > self.distance(hand[t - 2], hand[0]) * 1.15
            for t in (8, 12, 16, 20)
        )

    def palm_position(self, hand):
        points = (0, 5, 9, 13, 17)

        return (
            1 - sum(hand[i].x for i in points) / 5,
            sum(hand[i].y for i in points) / 5
        )

    def thumb_spread(self, hand):
        return (
            self.distance(hand[4], hand[5])
            / max(self.distance(hand[0], hand[9]), 0.0001)
        )

    def get_direction(self, hand, fingers):
        if fingers != (True, False, False, False):
            return None

        dx = (hand[5].x - hand[8].x) * 640
        dy = (hand[8].y - hand[5].y) * 480

        if abs(dx) >= abs(dy):
            return "SWIPE_RIGHT" if dx > 0 else "SWIPE_LEFT"

        return "SWIPE_DOWN" if dy > 0 else "SWIPE_UP"

    def is_ok(self, hand, fingers):
        _, middle, ring, pinky = fingers

        scale = max(self.distance(hand[0], hand[9]), 0.0001)
        threshold = 0.40 if self.ok_start is not None else 0.25

        return (
            middle and ring and pinky
            and self.distance(hand[4], hand[8]) / scale < threshold
        )

    def is_victory(self, hand, fingers):
        if fingers != (True, True, False, False):
            return False

        scale = max(self.distance(hand[0], hand[9]), 0.0001)

        separation = math.hypot(
            hand[8].x - hand[12].x,
            hand[8].y - hand[12].y
        ) / scale

        x, y, z = (
            (
                getattr(hand[8], a) - getattr(hand[5], a)
                + getattr(hand[12], a) - getattr(hand[9], a)
            ) / 2
            for a in ("x", "y", "z")
        )

        length = max(math.sqrt(x*x + y*y + z*z), 0.0001)

        return (
            separation > 0.45
            and y / length < -0.5
            and abs(z / length) < 0.45
        )

    def update_absence(self, now):
        self.cursor_allowed = False
        self.clear_play()
        self.back_start = None
        self.ok_start = None

        if self.absence_since is None:
            self.absence_since = now

        if now - self.absence_since >= self.absence_time:
            self.direction_ready = True
            self.hand_mode = None
            self.back_triggered = False
            self.ok_triggered = False

        self.debug = (
            "Pronto para apontar"
            if self.direction_ready
            else "Aguardando rearme"
        )

    def update_play(self, position, open_palm, fist, now):
        if open_palm:
            self.transition_start = None
            self.fist_since = None

            if (
                self.open_position is None
                or math.dist(position, self.open_position)
                > self.stability_threshold
            ):
                self.open_position = position
                self.open_since = now
                self.fist_armed = False

            if now - self.open_since >= self.play_open_hold:
                self.fist_armed = True
                self.debug = "Feche o punho"

            return None

        if (
            not self.fist_armed
            or math.dist(position, self.open_position)
            > self.stability_threshold * 2
        ):
            self.clear_play()
            return None

        if self.transition_start is None:
            self.transition_start = now

        if not fist:
            self.fist_since = None

            if now - self.transition_start > self.play_transition_time:
                self.clear_play()

            return None

        if self.fist_since is None:
            if now - self.transition_start > self.play_transition_time:
                self.clear_play()
                return None

            self.fist_since = now

        if now - self.fist_since >= self.play_fist_hold:
            self.clear_play()
            self.cursor_allowed = False
            self.direction_ready = False
            self.hand_mode = "BLOCKED"
            self.debug = "Play/Pause"

            return "PLAY"

        return None

    def update(self, hand, enabled=True, allow_ok=False):
        if not enabled:
            self.reset()
            return None

        now = time.monotonic()
        self.cursor_allowed = False

        if hand is None:
            self.update_absence(now)
            return None

        self.absence_since = None

        fingers = self.finger_states(hand)
        position = self.palm_position(hand)
        spread = self.thumb_spread(hand)

        if allow_ok and self.is_ok(hand, fingers):
            self.clear_play()
            self.direction_ready = False
            self.hand_mode = "BLOCKED"
            self.back_start = None
            self.back_triggered = False

            if self.ok_start is None:
                self.ok_start = now

            elapsed = now - self.ok_start
            self.debug = f"OK | {min(1, elapsed / self.hold_time):.0%}"

            if elapsed >= self.hold_time and not self.ok_triggered:
                self.ok_triggered = True
                return "TOGGLE_OVERLAY"

            return None

        self.ok_start = None
        self.ok_triggered = False

        if self.is_victory(hand, fingers):
            self.clear_play()
            self.direction_ready = False
            self.hand_mode = "BLOCKED"

            if self.back_start is None:
                self.back_start = now

            elapsed = now - self.back_start
            self.debug = f"Voltar | {min(1, elapsed / self.hold_time):.0%}"

            if elapsed >= self.hold_time and not self.back_triggered:
                self.back_triggered = True
                return "BACK"

            return None

        self.back_start = None
        self.back_triggered = False

        direction = self.get_direction(hand, fingers)

        if direction == "SWIPE_DOWN":
            self.cursor_allowed = False
            self.clear_play()

            if self.direction_ready:
                self.direction_ready = False
                self.hand_mode = "DIRECTION"
                self.debug = "Baixo"

                return "SWIPE_DOWN"

            self.hand_mode = "DIRECTION"
            self.debug = "Retire a mao para apontar novamente"

            return None

        if (
            direction == "SWIPE_UP"
            and spread >= self.thumb_open_threshold
            and self.hand_mode != "DIRECTION"
        ):
            self.hand_mode = "CURSOR"
            self.direction_ready = False
            self.clear_play()

        if self.hand_mode == "CURSOR" and not any(fingers[1:]):
            self.cursor_allowed = True
            self.clear_play()
            self.debug = "Cursor habilitado"

            return None

        if (
            direction
            and self.direction_ready
            and spread <= self.thumb_closed_threshold
        ):
            self.direction_ready = False
            self.hand_mode = "DIRECTION"
            self.clear_play()
            self.debug = direction

            return direction

        if all(fingers) and self.hand_mode == "CURSOR":
            self.hand_mode = None

        if self.hand_mode == "DIRECTION":
            self.debug = "Retire a mao para apontar novamente"
            return None

        return self.update_play(
            position,
            all(fingers),
            not any(fingers) and spread <= self.thumb_closed_threshold,
            now
        )

    def update_play_only(self, hand):
        self.cursor_allowed = False

        if hand is None:
            self.update_absence(time.monotonic())
            return None

        self.absence_since = None
        fingers = self.finger_states(hand)

        return self.update_play(
            self.palm_position(hand),
            all(fingers),
            not any(fingers)
            and self.thumb_spread(hand) <= self.thumb_closed_threshold,
            time.monotonic()
        )