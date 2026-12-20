import cv2
import math
import time
import mediapipe as mp

from pathlib import Path
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

BASE_DIR = Path(__file__).resolve().parent

hand_options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(
        model_asset_path=str(BASE_DIR / "models" / "hand_landmarker.task")
    ),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=4,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

pose_options = vision.PoseLandmarkerOptions(
    base_options=python.BaseOptions(
        model_asset_path=str(BASE_DIR / "models" / "pose_landmarker.task")
    ),
    running_mode=vision.RunningMode.VIDEO,
    num_poses=2,
    min_pose_detection_confidence=0.5,
    min_pose_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

hand_detector = vision.HandLandmarker.create_from_options(hand_options)
pose_detector = vision.PoseLandmarker.create_from_options(pose_options)

camera = cv2.VideoCapture(0)
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

colors = {
    1: (220, 100, 180),
    2: (100, 220, 100)
}

connections = [
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
    (11, 23),
    (12, 24),
    (23, 24)
]

last_timestamp = -1
cooperative = False


def position(point):
    return (
        639 - int(point.x * 640),
        int(point.y * 480)
    )


def visible(point):
    return point.visibility is not None and point.visibility >= 0.5


def center(pose):
    return (
        1 - (pose[11].x + pose[12].x) / 2
    )


def shoulder_width(pose):
    return math.dist(
        position(pose[11]),
        position(pose[12])
    )


def identify_players(poses):
    if not poses:
        return {}

    poses = sorted(poses, key=center)

    if not cooperative:
        pose = max(poses, key=shoulder_width)
        return {1: pose}

    if len(poses) == 1:
        player = 1 if center(poses[0]) <= 0.5 else 2
        return {player: poses[0]}

    return {
        1: poses[0],
        2: poses[1]
    }


def identify_hands(hands, players):
    candidates = []

    for hand_index, hand in enumerate(hands):
        wrist = position(hand[0])

        for player, pose in players.items():
            limit = max(
                40,
                min(100, shoulder_width(pose) * 0.65)
            )

            for side, index in (("E", 15), ("D", 16)):
                if not visible(pose[index]):
                    continue

                distance = math.dist(
                    wrist,
                    position(pose[index])
                )

                if distance <= limit:
                    candidates.append(
                        (distance / limit, hand_index, player, side)
                    )

    assignments = {}
    used_wrists = set()

    for _, hand_index, player, side in sorted(candidates):
        wrist = (player, side)

        if hand_index in assignments or wrist in used_wrists:
            continue

        assignments[hand_index] = wrist
        used_wrists.add(wrist)

    return assignments


def draw_players(frame, players):
    for player, pose in players.items():
        color = colors[player]

        for a, b in connections:
            if visible(pose[a]) and visible(pose[b]):
                cv2.line(
                    frame,
                    position(pose[a]),
                    position(pose[b]),
                    color,
                    3
                )

        for index in (11, 12, 13, 14, 15, 16, 23, 24):
            if visible(pose[index]):
                cv2.circle(
                    frame,
                    position(pose[index]),
                    5,
                    color,
                    -1
                )

        x, y = position(pose[0])

        label = (
            f"Jogador {player}"
            if cooperative
            else "Jogador"
        )

        cv2.putText(
            frame,
            label,
            (max(5, x - 65), max(25, y - 25)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2
        )


def draw_hands(frame, hands, assignments):
    for i, hand in enumerate(hands):
        player, side = assignments.get(i, (None, None))

        color = colors.get(player, (160, 160, 160))

        for point in hand:
            cv2.circle(
                frame,
                position(point),
                3,
                color,
                -1
            )

        if player is not None:
            x, y = position(hand[0])

            cv2.putText(
                frame,
                f"J{player} - {side}",
                (max(0, x - 30), max(20, y - 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2
            )


try:
    while camera.isOpened():
        success, frame = camera.read()

        if not success:
            break

        frame = cv2.resize(frame, (640, 480))
        display = cv2.flip(frame, 1)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        last_timestamp = max(
            time.monotonic_ns() // 1_000_000,
            last_timestamp + 1
        )

        hand_result = hand_detector.detect_for_video(
            image,
            last_timestamp
        )

        pose_result = pose_detector.detect_for_video(
            image,
            last_timestamp
        )

        hands = hand_result.hand_landmarks
        poses = pose_result.pose_landmarks

        players = identify_players(poses)
        assignments = identify_hands(hands, players)

        draw_players(display, players)
        draw_hands(display, hands, assignments)

        mode = "Cooperativo" if cooperative else "Individual"

        cv2.putText(
            display,
            f"Modo: {mode}",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        cv2.putText(
            display,
            f"Jogadores: {len(players)} | Maos: {len(hands)}",
            (10, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (255, 255, 255),
            2
        )

        cv2.putText(
            display,
            f"Maos identificadas: {len(assignments)}",
            (10, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (255, 255, 255),
            2
        )

        cv2.putText(
            display,
            "1: Individual | 2: Cooperativo | ESC: Sair",
            (10, 465),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (255, 255, 255),
            1
        )

        cv2.imshow("Sonarix - Player Tracking", display)

        key = cv2.waitKey(1) & 0xFF

        if key == 27:
            break

        if key == ord("1"):
            cooperative = False

        if key == ord("2"):
            cooperative = True

finally:
    camera.release()
    hand_detector.close()
    pose_detector.close()
    cv2.destroyAllWindows()