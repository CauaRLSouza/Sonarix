import cv2
import math
from itertools import product

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


class PlayerTracker:

    def __init__(self, base_dir):
        self.model_path = str(base_dir / "models" / "pose_landmarker.task")
        self.detector = None

        self.colors = {
            1: (0, 0, 255),
            2: (0, 220, 0)
        }

        self.hand_colors = {
            (1, "right"): (0, 0, 255),
            (1, "left"): (255, 100, 0),
            (2, "right"): (0, 220, 0),
            (2, "left"): (0, 140, 255)
        }

        self.connections = [
            (11, 12),
            (11, 13),
            (13, 15),
            (12, 14),
            (14, 16),
            (11, 23),
            (12, 24),
            (23, 24)
        ]

        self.clear()

    def initialize(self):
        if self.detector is not None:
            return

        options = vision.PoseLandmarkerOptions(
            base_options=python.BaseOptions(
                model_asset_path=self.model_path
            ),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=2,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5
        )

        self.detector = vision.PoseLandmarker.create_from_options(options)

    def clear(self):
        self.players = {}
        self.assignments = {}
        self.hands = {}

    def position(self, point):
        return (
            self.width - 1 - int(point.x * self.width),
            int(point.y * self.height)
        )

    def visible(self, point):
        return point.visibility is not None and point.visibility >= 0.5

    def center(self, pose):
        return 1 - (pose[11].x + pose[12].x) / 2

    def shoulder_width(self, pose):
        return math.dist(
            self.position(pose[11]),
            self.position(pose[12])
        )

    def identify_players(self, poses, cooperative):
        if not poses:
            return {}

        poses = sorted(poses, key=self.center)

        if not cooperative:
            return {
                1: max(poses, key=self.shoulder_width)
            }

        if len(poses) == 1:
            player = 1 if self.center(poses[0]) <= 0.5 else 2
            return {player: poses[0]}

        return {
            1: poses[0],
            2: poses[1]
        }

    def identify_hands(self, hands):
        slots = [
            (player, side, pose, index)
            for player, pose in self.players.items()
            for side, index in (
                ("left", 15),
                ("right", 16)
            )
        ]

        choices = []

        for hand in hands:
            wrist = self.position(hand[0])
            options = [(None, 1.05)]

            for player, side, pose, index in slots:
                visibility = pose[index].visibility

                if visibility is None or visibility < 0.25:
                    continue

                limit = max(
                    self.width * 0.075,
                    min(
                        self.width * 0.18,
                        self.shoulder_width(pose) * 0.95
                    )
                )

                distance = math.dist(
                    wrist,
                    self.position(pose[index])
                )

                if distance <= limit:
                    options.append(
                        (
                            (player, side),
                            distance / limit + 0.15 * (1 - visibility)
                        )
                    )

            choices.append(options)

        best = {}
        best_cost = float("inf")

        for combination in product(*choices):
            assigned = [
                slot for slot, _ in combination
                if slot is not None
            ]

            if len(assigned) != len(set(assigned)):
                continue

            cost = sum(
                value for _, value in combination
            )

            if cost < best_cost:
                best_cost = cost

                best = {
                    i: slot
                    for i, (slot, _) in enumerate(combination)
                    if slot is not None
                }

        return best

    def update(self, image, timestamp, hands, width, height, cooperative):
        self.initialize()

        self.width = width
        self.height = height

        result = self.detector.detect_for_video(
            image,
            timestamp
        )

        self.players = self.identify_players(
            result.pose_landmarks,
            cooperative
        )

        self.assignments = self.identify_hands(hands)

        self.hands = {
            player: {
                "left": None,
                "right": None
            }
            for player in self.players
        }

        for index, (player, side) in self.assignments.items():
            self.hands[player][side] = hands[index]

    def get_player(self, player):
        return self.players.get(player)

    def get_hand(self, player, side):
        return self.hands.get(player, {}).get(side)

    def draw(self, frame):
        for player, pose in self.players.items():
            color = self.colors[player]

            for a, b in self.connections:
                if self.visible(pose[a]) and self.visible(pose[b]):
                    cv2.line(
                        frame,
                        self.position(pose[a]),
                        self.position(pose[b]),
                        color,
                        2
                    )

            for index in (11, 12, 13, 14, 15, 16, 23, 24):
                if self.visible(pose[index]):
                    point_color = color

                    if index == 15:
                        point_color = self.hand_colors[(player, "left")]

                    elif index == 16:
                        point_color = self.hand_colors[(player, "right")]

                    cv2.circle(
                        frame,
                        self.position(pose[index]),
                        5,
                        point_color,
                        -1
                    )

            x, y = self.position(pose[0])

            cv2.putText(
                frame,
                f"Jogador {player}",
                (max(5, x - 65), max(25, y - 25)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2
            )

    def close(self):
        if self.detector is not None:
            self.detector.close()
            self.detector = None

        self.clear()