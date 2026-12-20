
import math


class GestureController:

    def __init__(self):

        self.cursor_x = None
        self.cursor_y = None

        self.smoothing = 0.25

        self.pinching = False
        self.pinch_threshold = 0.25
        self.release_threshold = 0.40

    def distance(self, a, b):

        return math.sqrt(
            (a.x - b.x) ** 2 +
            (a.y - b.y) ** 2 +
            (a.z - b.z) ** 2
        )

    def finger_extended(self, hand, tip, pip):

        wrist = hand[0]

        return (
            self.distance(hand[tip], wrist)
            > self.distance(hand[pip], wrist) * 1.15
        )

    def update(self, hand, width, height):

        index_extended = self.finger_extended(
            hand, 8, 6
        )

        middle_extended = self.finger_extended(
            hand, 12, 10
        )

        ring_extended = self.finger_extended(
            hand, 16, 14
        )

        pinky_extended = self.finger_extended(
            hand, 20, 18
        )

        palm_size = max(
            self.distance(hand[0], hand[9]),
            0.0001
        )

        pinch_distance = (
            self.distance(hand[4], hand[8])
            / palm_size
        )

        click = False

        if self.pinching:

            if pinch_distance > self.release_threshold:
                self.pinching = False

        pointing = (
            index_extended
            and not middle_extended
            and not ring_extended
            and not pinky_extended
        )

        if pointing and not self.pinching:

            # Mapear uma area reduzida da camera
            # para toda a superficie da interface.

            x = (1 - hand[8].x - 0.15) / 0.70
            y = (hand[8].y - 0.15) / 0.70

            x = max(0, min(1, x)) * (width - 1)
            y = max(0, min(1, y)) * (height - 1)

            if self.cursor_x is None:

                self.cursor_x = x
                self.cursor_y = y

            else:

                self.cursor_x += (
                    x - self.cursor_x
                ) * self.smoothing

                self.cursor_y += (
                    y - self.cursor_y
                ) * self.smoothing

        if (
            self.cursor_x is not None
            and not middle_extended
            and not ring_extended
            and not pinky_extended
            and pinch_distance < self.pinch_threshold
            and not self.pinching
        ):

            self.pinching = True
            click = True

        return {
            "x": int(self.cursor_x or 0),
            "y": int(self.cursor_y or 0),
            "active": pointing or self.pinching,
            "click": click,
            "pinching": self.pinching
        }

    def reset(self):

        self.cursor_x = None
        self.cursor_y = None
        self.pinching = False
