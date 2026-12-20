import cv2
import time

from ultralytics import YOLO


class ChordDetector:

    def __init__(self, base_dir):
        self.model_path = (
            base_dir / "runs" / "sertaneural_v1"
            / "weights" / "best.pt"
        )

        self.model = None
        self.confidence = 0.80
        self.image_size = 640
        self.interval = 0.15
        self.padding = 0.35
        self.last_update = 0

        self.colors = {
            1: (255, 100, 0),
            2: (0, 140, 255)
        }

        self.clear()

    def initialize(self):
        if self.model is None:
            self.model = YOLO(str(self.model_path))

    def clear(self):
        self.chords = {}
        self.crops = {}
        self.active_players = []
        self.last_update = 0

    def get_chord(self, player):
        result = self.chords.get(player)

        if result is None:
            return None

        return result["chord"]

    def hand_bounds(self, hand, width, height):
        xs = [point.x * width for point in hand]
        ys = [point.y * height for point in hand]

        x1 = min(xs)
        y1 = min(ys)
        x2 = max(xs)
        y2 = max(ys)

        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2

        size = max(x2 - x1, y2 - y1)
        size *= 1 + self.padding * 2

        half = size / 2

        return (
            max(0, int(center_x - half)),
            max(0, int(center_y - half)),
            min(width, int(center_x + half)),
            min(height, int(center_y + half))
        )

    def normalize_chord(self, name):
        name = str(name).strip().upper()

        if name in ("A", "B", "C", "D", "E", "F", "G"):
            return name

        return None

    def update(self, frame, player_tracker):
        now = time.monotonic()

        height, width = frame.shape[:2]

        hands = {}

        self.active_players = list(player_tracker.players)

        for player in self.active_players:
            hand = player_tracker.get_hand(player, "left")

            if hand is not None:
                hands[player] = self.hand_bounds(
                    hand,
                    width,
                    height
                )

        self.chords = {
            player: result
            for player, result in self.chords.items()
            if player in hands
        }

        self.crops = hands.copy()

        if not hands:
            self.chords = {}
            self.last_update = 0
            return

        if now - self.last_update < self.interval:
            return

        self.initialize()

        crops = []
        players = []

        for player, bounds in hands.items():
            x1, y1, x2, y2 = bounds

            crop = frame[y1:y2, x1:x2]

            if crop.size == 0:
                continue

            if crop.shape[0] < 20 or crop.shape[1] < 20:
                continue

            crops.append(crop)
            players.append(player)

        if not crops:
            self.chords = {}
            return

        results = self.model.predict(
            source=crops,
            conf=self.confidence,
            imgsz=self.image_size,
            device="cpu",
            verbose=False
        )

        self.chords = {}

        for player, result in zip(players, results):
            best = None

            crop_x1, crop_y1, _, _ = hands[player]

            for box in result.boxes:
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])

                chord = self.normalize_chord(
                    self.model.names[class_id]
                )

                if chord is None:
                    continue

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0].tolist()
                )

                bounds = (
                    x1 + crop_x1,
                    y1 + crop_y1,
                    x2 + crop_x1,
                    y2 + crop_y1
                )

                candidate = {
                    "player": player,
                    "chord": chord,
                    "confidence": confidence,
                    "bounds": bounds
                }

                if best is None:
                    best = candidate

                elif confidence > best["confidence"]:
                    best = candidate

            if best is not None:
                self.chords[player] = best

        self.last_update = time.monotonic()

    def draw_label(self, frame, label, position, color):
        cv2.putText(
            frame,
            label,
            position,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 0),
            4
        )

        cv2.putText(
            frame,
            label,
            position,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2
        )

    def draw(self, frame):
        height, width = frame.shape[:2]

        for player, bounds in self.crops.items():
            x1, y1, x2, y2 = bounds

            x1, x2 = width - x2, width - x1

            color = self.colors[player]

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (160, 160, 160),
                1
            )

            self.draw_label(
                frame,
                f"ROI J{player}",
                (x1, max(20, y1 - 8)),
                (200, 200, 200)
            )

        for player, result in self.chords.items():
            x1, y1, x2, y2 = result["bounds"]

            x1, x2 = width - x2, width - x1

            color = self.colors[player]

            label = (
                f"J{player}: {result['chord']} "
                f"{result['confidence']:.0%}"
            )

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            self.draw_label(
                frame,
                label,
                (x1, max(20, y1 - 10)),
                color
            )

        for index, player in enumerate(self.active_players):
            result = self.chords.get(player)

            if result is not None:
                status = (
                    f"{result['chord']} "
                    f"({result['confidence']:.0%})"
                )

            elif player in self.crops:
                status = "Nao reconhecido"

            else:
                status = "Mao nao localizada"

            label = f"J{player} | Acorde: {status}"

            position = (
                15,
                height - 20
                - (len(self.active_players) - index - 1) * 30
            )

            self.draw_label(
                frame,
                label,
                position,
                self.colors[player]
            )