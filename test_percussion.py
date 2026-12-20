import cv2
import time
import pygame
import mediapipe as mp

from pathlib import Path
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from player_tracking import PlayerTracker
from instrument_audio import InstrumentAudio
from percussion_controller import PercussionController


BASE_DIR = Path(__file__).resolve().parent

pygame.mixer.pre_init(44100, -16, 2, 256)
pygame.init()

audio = InstrumentAudio(BASE_DIR)
tracker = PlayerTracker(BASE_DIR)
percussion = PercussionController(audio)

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(
        model_asset_path=str(
            BASE_DIR / "models" / "hand_landmarker.task"
        )
    ),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=4,
    min_hand_detection_confidence=0.4,
    min_hand_presence_confidence=0.4,
    min_tracking_confidence=0.5
)

detector = vision.HandLandmarker.create_from_options(options)

camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

cooperative = True
show_landmarks = True

last_timestamp = -1
last_frame_time = time.monotonic()

fps = 0
total_hits = 0
last_hit = "Nenhuma"

window = "Sonarix - Virtual Percussion"

cv2.namedWindow(window, cv2.WINDOW_NORMAL)
cv2.resizeWindow(window, 1280, 720)

try:
    while camera.isOpened():
        success, frame = camera.read()

        if not success:
            break

        height, width = frame.shape[:2]

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        timestamp = max(
            time.monotonic_ns() // 1_000_000,
            last_timestamp + 1
        )

        last_timestamp = timestamp

        result = detector.detect_for_video(
            image,
            timestamp
        )

        tracker.update(
            image,
            timestamp,
            result.hand_landmarks,
            width,
            height,
            cooperative
        )

        display = cv2.flip(frame, 1)

        if cooperative:
            cv2.line(
                display,
                (width // 2, 0),
                (width // 2, height),
                (180, 180, 180),
                1
            )

        if show_landmarks:
            tracker.draw(display)

        hits = percussion.update(
            tracker,
            cooperative,
            result.hand_landmarks
        )

        percussion.draw(display, tracker)

        for hit in hits:
            total_hits += 1

            last_hit = (
                f"P{hit['player']} | "
                f"{hit['hand'].upper()} | "
                f"{hit['instrument'].upper()} | "
                f"{hit['intensity'] * 100:.0f}%"
            )

            print(last_hit)

        now = time.monotonic()

        current_fps = 1 / max(
            now - last_frame_time,
            0.001
        )

        fps = fps * 0.9 + current_fps * 0.1
        last_frame_time = now

        overlay = display.copy()

        cv2.rectangle(
            overlay,
            (0, 0),
            (width, 92),
            (15, 17, 23),
            -1
        )

        cv2.addWeighted(
            overlay, 0.8,
            display, 0.2,
            0, display
        )

        mode = "COOPERATIVO" if cooperative else "SOLO"

        lines = [
            f"SONARIX | PERCUSSAO VIRTUAL | {mode}",
            f"FPS: {fps:.1f} | Batidas: {total_hits} | Ultima: {last_hit}",
            "M: Modo | L: Landmarks | R: Reset | +/-: Sensibilidade | ESC: Sair"
        ]

        for i, line in enumerate(lines):
            cv2.putText(
                display,
                line,
                (15, 24 + i * 27),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (240, 240, 240),
                1,
                cv2.LINE_AA
            )

        cv2.putText(
            display,
            f"Velocidade minima: {percussion.min_speed:.2f}",
            (15, height - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

        cv2.imshow(window, display)

        key = cv2.waitKey(1) & 0xFF

        if key == 27:
            break

        elif key in (ord("m"), ord("M")):
            cooperative = not cooperative
            percussion.clear()
            tracker.clear()

        elif key in (ord("l"), ord("L")):
            show_landmarks = not show_landmarks

        elif key in (ord("r"), ord("R")):
            percussion.clear()
            total_hits = 0
            last_hit = "Nenhuma"

        elif key in (ord("+"), ord("=")):
            percussion.min_speed = max(
                0.15,
                percussion.min_speed - 0.10
            )

        elif key == ord("-"):
            percussion.min_speed = min(
                3.0,
                percussion.min_speed + 0.10
            )

finally:
    camera.release()
    detector.close()
    tracker.close()
    cv2.destroyAllWindows()
    pygame.quit()