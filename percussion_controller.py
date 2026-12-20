import cv2
import math
import time


class PercussionController:

    def __init__(self, audio):
        self.audio = audio
        self.pads = {}
        self.hands = {}
        self.flashes = {}
        self.smoothing = 0.25
        self.min_speed = 0.0

        self.instruments = [
            ("hihat", "CHIMBAL", (40, 190, 220)),
            ("crash", "PRATO", (210, 80, 160)),
            ("snare", "CAIXA", (220, 110, 40)),
            ("kick", "BUMBO", (60, 60, 220))
        ]

    def clear(self):
        self.pads.clear()
        self.hands.clear()
        self.flashes.clear()

    def update_pads(self, tracker, player, pose, cooperative):
        width = tracker.width
        height = tracker.height

        left = tracker.position(pose[11])
        right = tracker.position(pose[12])

        shoulder_width = math.dist(left, right)

        if shoulder_width < 30:
            return

        cx = (left[0] + right[0]) / 2
        sy = (left[1] + right[1]) / 2

        if cooperative:
            minimum = 12 if player == 1 else width / 2 + 12
            maximum = width / 2 - 12 if player == 1 else width - 12
        else:
            minimum = 12
            maximum = width - 12

        available = maximum - minimum
        scale = min(shoulder_width, available / 1.9)

        rx = scale * 0.42
        ry = scale * 0.23

        offset_x = scale * 0.48
        offset_y = scale * 0.65

        extent = offset_x + rx

        cx = max(
            minimum + extent,
            min(maximum - extent, cx)
        )

        upper_y = sy + scale * 0.40
        lower_y = upper_y + offset_y

        lower_y = min(
            lower_y,
            height - ry - 15
        )

        upper_y = lower_y - offset_y

        targets = [
            (cx - offset_x, upper_y),
            (cx + offset_x, upper_y),
            (cx - offset_x, lower_y),
            (cx + offset_x, lower_y)
        ]

        previous = self.pads.get(player, [])
        current = []

        for i, (name, label, color) in enumerate(self.instruments):
            x, y = targets[i]

            radius_x = rx
            radius_y = ry

            if previous:
                old = previous[i]
                a = self.smoothing

                x = old["x"] + (x - old["x"]) * a
                y = old["y"] + (y - old["y"]) * a

                radius_x = old["rx"] + (rx - old["rx"]) * a
                radius_y = old["ry"] + (ry - old["ry"]) * a

            radius_x = min(radius_x, available / 4)

            x = max(
                minimum + radius_x,
                min(maximum - radius_x, x)
            )

            current.append({
                "name": name,
                "label": label,
                "color": color,
                "x": x,
                "y": y,
                "rx": radius_x,
                "ry": radius_y
            })

        self.pads[player] = current

    def hand_position(self, tracker, hand):
        points = [
            tracker.position(hand[i])
            for i in (0, 5, 9, 13, 17)
        ]

        return (
            sum(p[0] for p in points) / len(points),
            sum(p[1] for p in points) / len(points)
        )

    def resolve_hands(self, tracker, raw_hands, cooperative):
        resolved = {}

        for player in tracker.players:
            for side in ("left", "right"):
                hand = tracker.get_hand(player, side)

                if hand is not None:
                    resolved[(player, side)] = hand

        if raw_hands is None:
            return resolved

        assigned = set(tracker.assignments.keys())
        pending = []

        for index, hand in enumerate(raw_hands):
            if index in assigned:
                continue

            x, y = self.hand_position(tracker, hand)

            if cooperative:
                player = 1 if x < tracker.width / 2 else 2
            else:
                player = 1

            if player not in self.pads:
                continue

            pending.append((player, hand, x, y))

        while pending:
            candidates = []

            for index, (player, hand, x, y) in enumerate(pending):
                for side in ("left", "right"):
                    key = (player, side)

                    if key in resolved:
                        continue

                    previous = self.hands.get(key)

                    if previous is not None:
                        distance = math.dist(
                            (x, y),
                            (previous["x"], previous["y"])
                        )
                    else:
                        pads = self.pads[player]

                        center = sum(
                            pad["x"] for pad in pads
                        ) / len(pads)

                        expected = (
                            center - 50
                            if side == "right"
                            else center + 50
                        )

                        distance = abs(x - expected) + 1000

                    candidates.append(
                        (distance, index, key)
                    )

            if not candidates:
                break

            _, index, key = min(
                candidates,
                key=lambda item: item[0]
            )

            _, hand, _, _ = pending.pop(index)
            resolved[key] = hand

        return resolved

    def inside_pad(self, x, y, pad, margin=1.0):
        dx = (x - pad["x"]) / (pad["rx"] * margin)
        dy = (y - pad["y"]) / (pad["ry"] * margin)

        return dx * dx + dy * dy <= 1.0

    def update_hand(self, tracker, key, hand, now):
        player, side = key

        x, y = self.hand_position(tracker, hand)

        state = self.hands.get(key, {
            "x": x,
            "y": y,
            "time": now,
            "contacts": set()
        })

        if now - state["time"] > 0.35:
            state["contacts"] = set()

        previous = state["contacts"]
        current = set()
        hits = []

        for pad in self.pads.get(player, []):
            name = pad["name"]

            margin = 1.08 if name in previous else 1.0

            if not self.inside_pad(x, y, pad, margin):
                continue

            current.add(name)

            if name in previous:
                continue

            played = self.audio.play(name, 1.0)

            self.flashes[(player, name)] = now + 0.15

            hits.append({
                "player": player,
                "hand": side,
                "instrument": name,
                "intensity": 1.0,
                "played": played
            })

        state["x"] = x
        state["y"] = y
        state["time"] = now
        state["contacts"] = current

        self.hands[key] = state

        return hits

    def update(self, tracker, cooperative=False, raw_hands=None):
        now = time.monotonic()
        hits = []

        for player in list(self.pads):
            if player not in tracker.players:
                self.pads.pop(player, None)

        for player, pose in tracker.players.items():
            if all(
                tracker.visible(pose[i])
                for i in (11, 12)
            ):
                self.update_pads(
                    tracker,
                    player,
                    pose,
                    cooperative
                )

        resolved = self.resolve_hands(
            tracker,
            raw_hands,
            cooperative
        )

        for key, hand in resolved.items():
            if key[0] not in self.pads:
                continue

            hits.extend(
                self.update_hand(
                    tracker,
                    key,
                    hand,
                    now
                )
            )

        for key in list(self.hands):
            if now - self.hands[key]["time"] > 0.35:
                self.hands.pop(key, None)

        return hits

    def draw(self, frame, tracker):
        now = time.monotonic()
        overlay = frame.copy()

        for player, pads in self.pads.items():
            for pad in pads:
                center = (
                    int(pad["x"]),
                    int(pad["y"])
                )

                axes = (
                    max(1, int(pad["rx"])),
                    max(1, int(pad["ry"]))
                )

                active = self.flashes.get(
                    (player, pad["name"]), 0
                ) > now

                color = (
                    (255, 255, 255)
                    if active
                    else pad["color"]
                )

                cv2.ellipse(
                    overlay,
                    center,
                    axes,
                    0, 0, 360,
                    color,
                    -1
                )

        cv2.addWeighted(
            overlay, 0.35,
            frame, 0.65,
            0, frame
        )

        for player, pads in self.pads.items():
            for pad in pads:
                center = (
                    int(pad["x"]),
                    int(pad["y"])
                )

                axes = (
                    max(1, int(pad["rx"])),
                    max(1, int(pad["ry"]))
                )

                active = self.flashes.get(
                    (player, pad["name"]), 0
                ) > now

                color = (
                    (255, 255, 255)
                    if active
                    else pad["color"]
                )

                cv2.ellipse(
                    frame,
                    center,
                    axes,
                    0, 0, 360,
                    color,
                    4 if active else 2
                )

                font_scale = max(
                    0.35,
                    min(0.7, pad["rx"] / 90)
                )

                size = cv2.getTextSize(
                    pad["label"],
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale,
                    1
                )[0]

                position = (
                    center[0] - size[0] // 2,
                    center[1] + size[1] // 2
                )

                cv2.putText(
                    frame,
                    pad["label"],
                    position,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA
                )

        for key, state in self.hands.items():
            if now - state["time"] > 0.12:
                continue

            color = tracker.hand_colors.get(
                key,
                (255, 255, 255)
            )

            position = (
                int(state["x"]),
                int(state["y"])
            )

            cv2.circle(
                frame,
                position,
                9,
                color,
                -1
            )

            cv2.circle(
                frame,
                position,
                12,
                (255, 255, 255),
                2
            )