import math
import time


class NavigationGestures:

    def __init__(self):
        self.hold_time = 0.7
        self.absence_time = 0.15
        self.play_open_hold = 0.35
        self.play_fist_hold = 0.2
        self.play_transition_time = 0.65
        self.stability_threshold = 0.05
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
        self.last_direction = None
        self.clear_play()
        self.debug = "Aguardando gesto"

    def clear_play(self):
        self.open_since = None
        self.open_position = None
        self.fist_armed = False
        self.transition_start = None
        self.fist_since = None

        if self.hand_mode == "PLAY_PENDING":
            self.hand_mode = None

    def distance(self, a, b):
        return math.sqrt(
            (a.x - b.x) ** 2 +
            (a.y - b.y) ** 2 +
            (a.z - b.z) ** 2
        )

    def palm_size(self, hand):
        return max(self.distance(hand[0], hand[9]), 0.0001)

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

    def thumb_extended(self, hand):
        direct = self.distance(hand[2], hand[4])

        total = (
            self.distance(hand[2], hand[3])
            + self.distance(hand[3], hand[4])
        )

        straightness = direct / max(total, 0.0001)

        spread = (
            self.distance(hand[4], hand[5])
            / self.palm_size(hand)
        )

        return straightness > 0.83 and spread > 0.55

    def pinch_distance(self, hand):
        return (
            self.distance(hand[4], hand[8])
            / self.palm_size(hand)
        )

    def get_direction(self, hand, fingers, thumb):
        index, middle, ring, pinky = fingers

        if index and not middle and not ring and pinky:
            return "SWIPE_LEFT"

        if thumb and not index and not middle and not ring and pinky:
            return "SWIPE_RIGHT"

        if thumb and not any(fingers):
            dx = (hand[4].x - hand[2].x) * 640
            dy = (hand[4].y - hand[2].y) * 480

            if abs(dy) >= abs(dx):
                return "SWIPE_UP" if dy < 0 else "SWIPE_DOWN"

        return None

    def is_ok(self, hand, fingers):
        _, middle, ring, pinky = fingers

        threshold = 0.40 if self.ok_start is not None else 0.25

        return (
            middle and ring and pinky
            and self.pinch_distance(hand) < threshold
        )

    def is_victory(self, hand, fingers):
        if fingers != (True, True, False, False):
            return False

        separation = math.hypot(
            hand[8].x - hand[12].x,
            hand[8].y - hand[12].y
        ) / self.palm_size(hand)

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

        if self.absence_since is None:
            self.absence_since = now

        if now - self.absence_since >= self.absence_time:
            self.direction_ready = True
            self.hand_mode = None
            self.last_direction = None
            self.back_start = None
            self.back_triggered = False
            self.ok_start = None
            self.ok_triggered = False
            self.clear_play()

        self.debug = (
            "Pronto para novo gesto"
            if self.direction_ready
            else "Aguardando rearme"
        )

    def update_play(self, position, open_palm, fist, now):
        if open_palm:
            self.hand_mode = "PLAY_PENDING"
            self.direction_ready = False
            self.cursor_allowed = False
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

        if not self.fist_armed:
            self.clear_play()
            return None

        if math.dist(position, self.open_position) > self.stability_threshold * 2:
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
        thumb = self.thumb_extended(hand)
        pinch = self.pinch_distance(hand)

        open_palm = all(fingers)
        fist = not any(fingers)
        pointing = fingers == (True, False, False, False)

        if self.hand_mode == "PLAY_PENDING" or self.fist_armed:
            action = self.update_play(
                position,
                open_palm,
                fist,
                now
            )

            if action is not None:
                return action

            if self.hand_mode == "PLAY_PENDING" or self.fist_armed:
                return None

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

        if open_palm:
            self.hand_mode = "PLAY_PENDING"
            self.direction_ready = False

            return self.update_play(
                position,
                open_palm,
                fist,
                now
            )

        self.clear_play()

        if self.hand_mode == "CURSOR":
            if not any(fingers[1:]) and (pointing or pinch < 0.40):
                self.cursor_allowed = True
                self.debug = "Cursor habilitado"
                return None

            self.hand_mode = None

        if pointing:
            self.hand_mode = "CURSOR"
            self.cursor_allowed = True
            self.direction_ready = True
            self.last_direction = None
            self.debug = "Cursor habilitado"

            return None

        direction = self.get_direction(hand, fingers, thumb)

        if direction:
            if self.direction_ready or direction != self.last_direction:
                self.direction_ready = False
                self.hand_mode = "DIRECTION"
                self.last_direction = direction
                self.debug = direction

                return direction

            self.debug = "Gesto ja executado"
            return None

        self.hand_mode = None
        self.debug = "Aguardando gesto"

        return None

    def update_play_only(self, hand):
        self.cursor_allowed = False
        now = time.monotonic()

        if hand is None:
            self.update_absence(now)
            return None

        self.absence_since = None

        fingers = self.finger_states(hand)

        return self.update_play(
            self.palm_position(hand),
            all(fingers),
            not any(fingers),
            now
        )