import sys
import time
import math
import cv2
import pygame
import mediapipe as mp

from pathlib import Path
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from music_library import load_songs, format_duration
from audio_player import AudioPlayer
from gesture_controller import GestureController
from navigation_gestures import NavigationGestures
from session import GameMode, Participants, SessionState, SessionManager
from session_setup import SessionSetup
from performance import PerformanceScreen
from player_tracking import PlayerTracker
from chord_detector import ChordDetector

BASE_DIR = Path(__file__).resolve().parent

pygame.init()

screen = pygame.display.set_mode((1280, 720), pygame.RESIZABLE)
pygame.display.set_caption("Sonarix")
clock = pygame.time.Clock()

audio = AudioPlayer()
gesture = GestureController()
navigation = NavigationGestures()
session = SessionManager()
session_setup = SessionSetup(session)
performance = PerformanceScreen(session)
player_tracker = PlayerTracker(BASE_DIR)
chord_detector = ChordDetector(BASE_DIR)

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(
        model_asset_path=str(BASE_DIR / "models" / "hand_landmarker.task")
    ),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=4,
    min_hand_detection_confidence=0.4,
    min_hand_presence_confidence=0.4,
    min_tracking_confidence=0.5
)

detector = vision.HandLandmarker.create_from_options(options)

camera = cv2.VideoCapture(0)
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

BG = (16, 18, 24)
SIDEBAR = (21, 23, 31)
PANEL = (29, 32, 42)
HOVER = (40, 43, 56)
PURPLE = (139, 92, 246)
PURPLE_DARK = (45, 34, 70)
PURPLE_LIGHT = (196, 181, 253)
WHITE = (242, 242, 247)
GRAY = (155, 158, 173)
DARK_GRAY = (62, 65, 80)
GREEN = (34, 197, 94)
RED = (239, 68, 68)

SIDEBAR_WIDTH = 240
PLAYER_HEIGHT = 100

font_logo = pygame.font.SysFont("Segoe UI", 30, bold=True)
font_title = pygame.font.SysFont("Segoe UI", 32, bold=True)
font_subtitle = pygame.font.SysFont("Segoe UI", 21, bold=True)
font_normal = pygame.font.SysFont("Segoe UI", 17)
font_small = pygame.font.SysFont("Segoe UI", 14)

sections = [
    "Início", "Biblioteca", "Modo livre",
    "Cooperativo", "Gestos", "Configurações"
]

songs = load_songs()

current_section = 0
selected_song = None
scroll_offset = 0
keyboard_focus = None

camera_visible = True
landmarks_visible = True
vision_enabled = True
camera_surface = None

last_timestamp = -1
last_camera_update = 0

detected_hands = []
control_hand_position = None
control_hand_missing_since = None

virtual_cursor = None
virtual_pinching = False

last_gesture = ""
last_gesture_time = 0
status_message = ""
status_until = 0

clickable = []
running = True


def text(content, position, font=font_normal, color=WHITE):
    surface = font.render(str(content), True, color)
    screen.blit(surface, position)
    return surface.get_rect(topleft=position)


def fitted_text(content, position, max_width, font=font_normal, color=WHITE):
    content = str(content)

    if font.size(content)[0] > max_width:
        while content and font.size(content + "...")[0] > max_width:
            content = content[:-1]

        content += "..."

    return text(content, position, font, color)


def rounded_rect(color, rect, radius=12):
    pygame.draw.rect(screen, color, rect, border_radius=radius)


def centered_text(content, rect, font=font_normal, color=WHITE):
    surface = font.render(str(content), True, color)
    screen.blit(surface, surface.get_rect(center=rect.center))


def pointer_position():
    return virtual_cursor if virtual_cursor is not None else pygame.mouse.get_pos()


def button(rect, label, action, active=False, primary=False):
    hovered = rect.collidepoint(pointer_position())

    color = (
        PURPLE if primary
        else PURPLE_DARK if active
        else HOVER if hovered
        else PANEL
    )

    rounded_rect(color, rect)
    centered_text(label, rect, color=PURPLE_LIGHT if active else WHITE)
    clickable.append((rect, action))


def notify(message):
    global status_message, status_until

    status_message = message
    status_until = time.monotonic() + 3


def change_section(index):
    global current_section, scroll_offset, keyboard_focus

    index %= len(sections)

    if index != current_section:
        current_section = index
        scroll_offset = 0
        keyboard_focus = None
        clickable.clear()


def reset_cursor():
    global virtual_cursor, virtual_pinching

    virtual_cursor = None
    virtual_pinching = False
    gesture.reset()


def reset_controls():
    global keyboard_focus

    reset_cursor()
    keyboard_focus = None
    clickable.clear()


def open_session(mode, cooperative=False):
    if session.open_setup(mode):
        audio.stop()
        session_setup.reset()

        if cooperative:
            session.config.participants = Participants.COOPERATIVE

        reset_controls()


def start_session():
    if session.state != SessionState.SETUP:
        return

    if not session.config.is_valid():
        notify("Selecione uma música")
        return

    try:
        audio.stop()

        if session.config.mode != GameMode.FREE and session.config.song_path:
            audio.play(session.config.song_path)

        if session.start():
            reset_controls()

    except Exception as error:
        audio.stop()
        notify(f"Erro ao iniciar sessão: {error}")


def pause_session():
    if session.pause():
        audio.pause()
        reset_controls()


def resume_session():
    if not session.is_paused:
        return

    try:
        if session.config.mode != GameMode.FREE:
            path = str(session.config.song_path)

            if audio.current_song is None or str(audio.current_song) != path:
                audio.play(path)
            elif audio.paused:
                audio.resume()
            elif not audio.is_playing():
                audio.play(path)

        if session.resume():
            reset_controls()

    except Exception as error:
        audio.stop()
        notify(f"Erro ao retomar sessão: {error}")


def change_session_song(direction):
    if (
        session.state not in (SessionState.SETUP, SessionState.PAUSED)
        or session.config.mode == GameMode.FREE
    ):
        return

    if not songs:
        notify("Nenhuma música disponível")
        return

    current = next(
        (
            i for i, song in enumerate(songs)
            if str(song["path"]) == str(session.config.song_path)
        ),
        None
    )

    index = (current + direction) % len(songs) if current is not None else 0
    song = songs[index]

    if str(session.config.song_path) != str(song["path"]):
        audio.stop()

    session.config.song_path = str(song["path"])
    session_setup.song_index = index

    notify(f'Música: {song["title"]}')


def toggle_overlay():
    if session.is_paused:
        session.config.instrument_overlay = not session.config.instrument_overlay

        status = "ativado" if session.config.instrument_overlay else "desativado"

        notify(f"Instrumento visual {status}")


def toggle_session():
    if session.is_playing:
        pause_session()
    elif session.is_paused:
        resume_session()
    elif session.state == SessionState.SETUP:
        start_session()


def finish_session():
    audio.stop()
    session.finish()
    player_tracker.clear()
    chord_detector.clear()
    reset_controls()


def go_back():
    if not session.is_playing and session.back():
        audio.stop()
        reset_controls()


def start_song(index):
    global selected_song

    if not songs:
        notify("Nenhuma música disponível")
        return

    index %= len(songs)

    try:
        audio.play(str(songs[index]["path"]))
        selected_song = index
        reset_controls()

    except Exception as error:
        notify(f"Erro ao reproduzir: {error}")


def toggle_play():
    if audio.is_playing():
        audio.pause()
    elif audio.paused:
        audio.resume()
    elif selected_song is not None:
        start_song(selected_song)
    elif songs:
        start_song(0)
    else:
        notify("Nenhuma música disponível")

    reset_controls()


def next_song(direction):
    if songs:
        start_song(0 if selected_song is None else selected_song + direction)


def refresh_library():
    global songs, selected_song, scroll_offset

    current_path = (
        str(songs[selected_song]["path"])
        if selected_song is not None else None
    )

    songs = load_songs()

    selected_song = next(
        (
            i for i, song in enumerate(songs)
            if str(song["path"]) == current_path
        ),
        None
    )

    if current_path is not None and selected_song is None:
        audio.stop()

    scroll_offset = 0
    notify("Biblioteca atualizada")


def change_volume(value):
    audio.set_volume(value)


def move_focus(direction):
    global keyboard_focus

    if not clickable:
        return

    if keyboard_focus is None:
        keyboard_focus = 0 if direction > 0 else len(clickable) - 1
    else:
        keyboard_focus = (keyboard_focus + direction) % len(clickable)


def handle_action(action):
    global camera_visible, landmarks_visible, vision_enabled

    kind, value = action

    if session.is_playing:
        return

    if session.state == SessionState.SETUP:
        if kind == "setup_start":
            start_session()
        elif kind == "setup_back":
            go_back()
        else:
            session_setup.handle_action(action, songs)

        return

    if session.is_paused:
        actions = {
            "session_resume": resume_session,
            "session_finish": finish_session,
            "toggle_overlay": toggle_overlay,
            "setup_back": go_back
        }

        if kind in actions:
            actions[kind]()
        elif kind == "session_song":
            change_session_song(value)

        return

    if kind == "open_setup":
        open_session(value)

    elif kind == "section":
        if value in (2, 3):
            open_session(GameMode.FREE, value == 3)
        else:
            change_section(value)

    elif kind == "song":
        start_song(value)

    elif kind == "volume":
        change_volume(value)

    elif kind == "camera":
        camera_visible = not camera_visible

    elif kind == "landmarks":
        landmarks_visible = not landmarks_visible

    elif kind == "vision":
        vision_enabled = not vision_enabled
        reset_controls()

    else:
        actions = {
            "refresh": refresh_library,
            "play": toggle_play,
            "next": lambda: next_song(1),
            "previous": lambda: next_song(-1),
            "back": go_back
        }

        if kind in actions:
            actions[kind]()


def click_at(position):
    for rect, action in reversed(clickable):
        if rect.collidepoint(position):
            handle_action(action)
            return


def handle_navigation(action):
    global last_gesture, last_gesture_time, scroll_offset

    labels = {
        "SWIPE_LEFT": "Esquerda",
        "SWIPE_RIGHT": "Direita",
        "SWIPE_UP": "Cima",
        "SWIPE_DOWN": "Baixo",
        "BACK": "Voltar",
        "PLAY": "Play/Pause",
        "TOGGLE_OVERLAY": "OK"
    }

    last_gesture = labels.get(action, action)
    last_gesture_time = time.monotonic()

    if session.is_playing:
        if action == "PLAY":
            pause_session()

        return

    if action == "TOGGLE_OVERLAY":
        toggle_overlay()
        return

    if (
        session.state in (SessionState.SETUP, SessionState.PAUSED)
        and session.config.mode != GameMode.FREE
    ):
        offsets = {
            "SWIPE_LEFT": -1,
            "SWIPE_RIGHT": 1,
            "SWIPE_UP": 2,
            "SWIPE_DOWN": -2
        }

        if action in offsets:
            change_session_song(offsets[action])
            return

    if action == "BACK":
        go_back()
        return

    if action == "PLAY":
        if session.state == SessionState.MENU:
            toggle_play()
        else:
            toggle_session()

        return

    if session.state == SessionState.MENU:
        available = [0, 1, 4, 5]

        if action in ("SWIPE_LEFT", "SWIPE_RIGHT"):
            index = available.index(current_section) if current_section in available else 0
            direction = -1 if action == "SWIPE_LEFT" else 1

            change_section(available[(index + direction) % len(available)])

        elif current_section == 1:
            if action == "SWIPE_UP":
                scroll_offset -= 80
            elif action == "SWIPE_DOWN":
                scroll_offset += 80

    elif session.state == SessionState.SETUP or session.is_paused:
        if action in ("SWIPE_LEFT", "SWIPE_UP"):
            move_focus(-1)
        elif action in ("SWIPE_RIGHT", "SWIPE_DOWN"):
            move_focus(1)


def detect_hand(frame, display, show_points):
    global last_timestamp, detected_hands
    global control_hand_position, control_hand_missing_since

    height, width = frame.shape[:2]

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    last_timestamp = max(
        time.monotonic_ns() // 1_000_000,
        last_timestamp + 1
    )

    result = detector.detect_for_video(image, last_timestamp)

    detected_hands = result.hand_landmarks
    now = time.monotonic()

    in_performance = session.is_playing or session.is_paused

    if in_performance:
        player_tracker.update(
            image,
            last_timestamp,
            detected_hands,
            width,
            height,
            session.config.participants == Participants.COOPERATIVE
        )

        if show_points:
            player_tracker.draw(display)

        if session.is_playing:
            chord_detector.update(
                frame,
                player_tracker
            )

            chord_detector.draw(display)

        else:
            chord_detector.clear()

    else:
        player_tracker.clear()
        chord_detector.clear()

    colors = [
        (180, 100, 255),
        (100, 255, 100),
        (255, 180, 100),
        (100, 220, 255)
    ]

    if show_points:
        for i, hand in enumerate(detected_hands):
            if in_performance:
                player, side = player_tracker.assignments.get(
                    i, (None, None)
                )

                color = player_tracker.hand_colors.get(
                    (player, side),
                    (160, 160, 160)
                )

            else:
                color = colors[i % len(colors)]

            for point in hand:
                position = (
                    width - 1 - int(point.x * width),
                    int(point.y * height)
                )

                cv2.circle(display, position, 4, color, -1)

        if in_performance:
            diagnostic = (
                f"Maos: {len(detected_hands)} | "
                f"Associadas: {len(player_tracker.assignments)}"
            )

            cv2.putText(
                display,
                diagnostic,
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 0, 0),
                4
            )

            cv2.putText(
                display,
                diagnostic,
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2
            )

    if not detected_hands:
        if control_hand_missing_since is None:
            control_hand_missing_since = now

        if now - control_hand_missing_since >= 0.25:
            control_hand_position = None

        return None

    def palm_position(hand):
        points = (0, 5, 9, 13, 17)

        return (
            sum(hand[i].x for i in points) / 5,
            sum(hand[i].y for i in points) / 5
        )

    if control_hand_position is None:
        hand = detected_hands[0]

    else:
        hand = min(
            detected_hands,
            key=lambda h: math.dist(
                palm_position(h),
                control_hand_position
            )
        )

        distance = math.dist(
            palm_position(hand),
            control_hand_position
        )

        if distance > 0.20:
            if control_hand_missing_since is None:
                control_hand_missing_since = now

            if now - control_hand_missing_since >= 0.25:
                control_hand_position = None

            return None

    control_hand_position = palm_position(hand)
    control_hand_missing_since = None

    return hand


def update_camera(width, height):
    global camera_surface, last_camera_update
    global virtual_cursor, virtual_pinching
    global detected_hands, control_hand_position
    global control_hand_missing_since

    now = time.monotonic()

    if now - last_camera_update < 1 / 30:
        return

    last_camera_update = now

    if not camera.isOpened():
        camera_surface = None
        detected_hands = []
        control_hand_position = None
        control_hand_missing_since = None
        player_tracker.clear()
        chord_detector.clear()
        reset_cursor()
        navigation.reset()
        return

    in_performance = session.is_playing or session.is_paused

    preview_enabled = (
        session.config.camera_visible
        if in_performance else camera_visible
    )

    if not vision_enabled:
        detected_hands = []
        control_hand_position = None
        control_hand_missing_since = None
        player_tracker.clear()
        chord_detector.clear()

    if not vision_enabled and not preview_enabled and not in_performance:
        camera_surface = None
        reset_cursor()
        navigation.reset()
        return

    success, frame = camera.read()

    if not success:
        camera_surface = None
        detected_hands = []
        control_hand_position = None
        control_hand_missing_since = None
        player_tracker.clear()
        chord_detector.clear()
        reset_cursor()
        navigation.reset()
        return

    frame_height, frame_width = frame.shape[:2]

    display = cv2.flip(frame, 1)

    playing = session.is_playing or (
        session.state == SessionState.MENU and audio.is_playing()
    )

    show_points = (
        session.config.landmarks_visible
        if in_performance else landmarks_visible
    )

    hand = detect_hand(frame, display, show_points) if vision_enabled else None

    if playing:
        reset_cursor()

        if vision_enabled:
            action = navigation.update_play_only(hand)

            if action == "PLAY":
                handle_navigation(action)
        else:
            navigation.reset()

    elif not vision_enabled:
        reset_cursor()
        navigation.reset()

    elif hand is not None:
        action = navigation.update(
            hand,
            allow_ok=session.is_paused
        )

        if action:
            handle_navigation(action)
            reset_cursor()

        elif not navigation.cursor_allowed:
            reset_cursor()

        else:
            cursor = gesture.update(hand, width, height)

            virtual_cursor = (
                (cursor["x"], cursor["y"])
                if cursor["active"] else None
            )

            virtual_pinching = (
                cursor["pinching"]
                if cursor["active"] else False
            )

            if cursor["click"]:
                click_at((cursor["x"], cursor["y"]))

    else:
        reset_cursor()
        navigation.update(None)

    if preview_enabled:
        display = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)

        camera_surface = pygame.image.frombuffer(
            display.tobytes(),
            (frame_width, frame_height),
            "RGB"
        ).copy()

    else:
        camera_surface = None


def draw_logo():
    for i, height in enumerate([14, 25, 38, 25, 14]):
        rounded_rect(
            PURPLE,
            pygame.Rect(
                30 + i * 7,
                38 + (38 - height) // 2,
                4,
                height
            ),
            2
        )

    text("SONARIX", (75, 36), font_logo)
    text("MUSIC IN MOTION", (31, 88), font_small, GRAY)


def draw_sidebar(width, height):
    pygame.draw.rect(
        screen,
        SIDEBAR,
        (0, 0, SIDEBAR_WIDTH, height - PLAYER_HEIGHT)
    )

    draw_logo()
    text("MENU", (30, 139), font_small, GRAY)

    for i, section in enumerate(sections):
        rect = pygame.Rect(
            15,
            175 + i * 54,
            SIDEBAR_WIDTH - 30,
            45
        )

        active = i == current_section
        hovered = rect.collidepoint(pointer_position())

        if active or hovered:
            rounded_rect(PURPLE_DARK if active else HOVER, rect, 9)

        if active:
            rounded_rect(
                PURPLE,
                pygame.Rect(rect.x, rect.y + 8, 4, rect.height - 16),
                2
            )

        text(
            section,
            (rect.x + 20, rect.y + 11),
            font_normal,
            PURPLE_LIGHT if active else GRAY
        )

        clickable.append((rect, ("section", i)))

    text(
        "SONARIX 0.3",
        (30, height - PLAYER_HEIGHT - 35),
        font_small,
        GRAY
    )


def draw_home(width, height):
    x = SIDEBAR_WIDTH + 35
    available = width - x - 35
    content_width = available - 220 if camera_visible else available

    text("Bem-vindo ao Sonarix", (x, 35), font_title)
    text("Transforme seus movimentos em música.", (x, 85), font_normal, GRAY)

    rounded_rect(
        PURPLE_DARK,
        pygame.Rect(x, 130, available, 180),
        18
    )

    text("Sua música. Seus movimentos.", (x + 25, 153), font_subtitle, PURPLE_LIGHT)
    text("Toque instrumentos virtuais sem precisar", (x + 25, 195))
    text("de instrumentos físicos.", (x + 25, 222))

    button(
        pygame.Rect(x + 25, 257, 180, 38),
        "Explorar biblioteca",
        ("section", 1),
        primary=True
    )

    text("Escolha como tocar", (x, 340), font_subtitle)

    cards = [
        ("Livre", "Toque sem restrições.", GameMode.FREE),
        ("Guiado", "Acompanhe a música.", GameMode.GUIDED),
        ("Assistido", "Concentre-se no ritmo.", GameMode.ASSISTED)
    ]

    gap = 15
    card_width = (content_width - gap * 2) // 3

    for i, (title, description, mode) in enumerate(cards):
        rect = pygame.Rect(
            x + i * (card_width + gap),
            385,
            card_width,
            145
        )

        hovered = rect.collidepoint(pointer_position())

        rounded_rect(HOVER if hovered else PANEL, rect, 14)

        text(title, (rect.x + 15, rect.y + 18), font_subtitle, PURPLE_LIGHT)

        fitted_text(
            description,
            (rect.x + 15, rect.y + 60),
            card_width - 30,
            font_small,
            GRAY
        )

        text(
            "Explorar",
            (rect.x + 15, rect.bottom - 35),
            font_normal,
            PURPLE_LIGHT
        )

        clickable.append((rect, ("open_setup", mode)))


def draw_library(width, height):
    global scroll_offset

    x = SIDEBAR_WIDTH + 35
    available = width - x - 35

    text("Biblioteca musical", (x, 35), font_title)
    text(f"{len(songs)} músicas disponíveis", (x, 85), font_normal, GRAY)

    button(
        pygame.Rect(width - 175, 45, 140, 38),
        "Atualizar",
        ("refresh", None)
    )

    row_height = 80
    list_top = 135

    list_bottom = (
        height - PLAYER_HEIGHT - 15
        - (180 if camera_visible else 0)
    )

    max_scroll = max(
        0,
        len(songs) * row_height - (list_bottom - list_top)
    )

    scroll_offset = max(0, min(scroll_offset, max_scroll))

    old_clip = screen.get_clip()

    screen.set_clip(
        pygame.Rect(
            x,
            list_top,
            available,
            max(0, list_bottom - list_top)
        )
    )

    for i, song in enumerate(songs):
        rect = pygame.Rect(
            x,
            list_top + i * row_height - scroll_offset,
            available,
            68
        )

        if rect.bottom <= list_top or rect.top >= list_bottom:
            continue

        active = selected_song == i
        hovered = rect.collidepoint(pointer_position())

        color = (
            PURPLE_DARK if active
            else HOVER if hovered
            else PANEL
        )

        rounded_rect(color, rect, 10)

        cover = pygame.Rect(rect.x + 10, rect.y + 9, 50, 50)

        rounded_rect(PURPLE_DARK, cover, 8)

        text("♫", (cover.x + 15, cover.y + 6), font_logo, PURPLE_LIGHT)

        fitted_text(
            song["title"],
            (rect.x + 75, rect.y + 10),
            available - 210
        )

        fitted_text(
            song["artist"],
            (rect.x + 75, rect.y + 37),
            available - 210,
            font_small,
            GRAY
        )

        text(
            format_duration(song["duration"]),
            (rect.right - 105, rect.y + 23),
            font_small,
            GRAY
        )

        if active and audio.is_playing():
            for j in range(3):
                bar_height = 8 + int(
                    12 * abs(math.sin(time.monotonic() * 6 + j))
                )

                bar = pygame.Rect(
                    rect.right - 43 + j * 7,
                    rect.centery - bar_height // 2,
                    4,
                    bar_height
                )

                rounded_rect(PURPLE_LIGHT, bar, 2)

        else:
            pygame.draw.polygon(
                screen,
                PURPLE_LIGHT,
                [
                    (rect.right - 40, rect.y + 23),
                    (rect.right - 40, rect.y + 45),
                    (rect.right - 23, rect.y + 34)
                ]
            )

        clickable.append(
            (rect.clip(screen.get_clip()), ("song", i))
        )

    screen.set_clip(old_clip)

    if not songs:
        text("Nenhuma música encontrada.", (x, 160), font_normal, GRAY)


def draw_gestures(width, height):
    x = SIDEBAR_WIDTH + 35
    available = width - x - 35 - (220 if camera_visible else 0)

    text("Controles gestuais", (x, 35), font_title)
    text("Controle o Sonarix sem tocar no computador.", (x, 85), font_normal, GRAY)

    controls = [
        ("Indicador estendido", "Mover o cursor virtual"),
        ("Pinça", "Selecionar"),
        ("Polegar para cima", "Cima / Avançar duas músicas"),
        ("Polegar para baixo", "Baixo / Voltar duas músicas"),
        ("Shaka", "Direita / Próxima música"),
        ("Chifres", "Esquerda / Música anterior"),
        ("V de voltar", "Retornar um nível na interface"),
        ("Palma aberta seguida de punho", "Reproduzir, pausar ou retomar"),
        ("OK", "Alternar contorno do instrumento durante a pausa")
    ]

    bottom = height - PLAYER_HEIGHT - 45
    gap = 7
    card_height = min(55, (bottom - 120 - gap * 8) // 9)

    for i, (name, description) in enumerate(controls):
        rect = pygame.Rect(
            x,
            120 + i * (card_height + gap),
            available,
            card_height
        )

        rounded_rect(PANEL, rect, 8)

        fitted_text(
            name,
            (rect.x + 15, rect.y + 2),
            rect.width - 30,
            font_normal,
            PURPLE_LIGHT
        )

        fitted_text(
            description,
            (rect.x + 15, rect.bottom - 18),
            rect.width - 30,
            font_small,
            GRAY
        )

    fitted_text(
        "Retire a mão para repetir um comando. Durante a execução: só Play/Pause.",
        (x, bottom + 10),
        available,
        font_small,
        PURPLE_LIGHT
    )


def draw_settings(width, height):
    x = SIDEBAR_WIDTH + 35
    available = width - x - 35

    text("Configurações", (x, 35), font_title)

    settings = [
        ("Reconhecimento gestual", vision_enabled, "vision"),
        ("Prévia da câmera", camera_visible, "camera"),
        ("Landmarks das mãos", landmarks_visible, "landmarks")
    ]

    for i, (name, enabled, action) in enumerate(settings):
        rect = pygame.Rect(x, 130 + i * 75, available, 60)

        rounded_rect(PANEL, rect, 10)
        text(name, (rect.x + 20, rect.y + 18))

        button(
            pygame.Rect(rect.right - 130, rect.y + 10, 110, 40),
            "Ativado" if enabled else "Desativado",
            (action, None),
            active=enabled
        )

    text("Volume", (x, 375), font_subtitle)

    button(
        pygame.Rect(x, 415, 50, 40),
        "-",
        ("volume", audio.volume - 0.1)
    )

    text(f"{audio.volume:.0%}", (x + 70, 423))

    button(
        pygame.Rect(x + 140, 415, 50, 40),
        "+",
        ("volume", audio.volume + 0.1)
    )


def draw_camera(width, height):
    if not camera_visible:
        return

    preview_width = 200

    if camera_surface is not None:
        source_width, source_height = camera_surface.get_size()

        preview_height = max(
            1,
            int(preview_width * source_height / source_width)
        )

    else:
        preview_height = 112

    x = width - preview_width - 20
    y = height - PLAYER_HEIGHT - preview_height - 42

    container = pygame.Rect(
        x - 5,
        y - 28,
        preview_width + 10,
        preview_height + 33
    )

    rounded_rect(PANEL, container, 10)

    active = vision_enabled and camera.isOpened()

    pygame.draw.circle(
        screen,
        GREEN if active else RED,
        (x + 8, y - 14),
        4
    )

    label = (
        "Só Play/Pause"
        if active and audio.is_playing()
        else "Visão ativa" if active
        else "Visão desativada"
    )

    text(label, (x + 20, y - 23), font_small, GRAY)

    close_rect = pygame.Rect(
        x + preview_width - 23,
        y - 26,
        23,
        23
    )

    text("×", (close_rect.x + 5, close_rect.y), font_normal, GRAY)

    clickable.extend([
        (container, ("noop", None)),
        (close_rect, ("camera", None))
    ])

    if camera_surface is not None:
        preview = pygame.transform.smoothscale(
            camera_surface,
            (preview_width, preview_height)
        )

        screen.blit(preview, (x, y))

    else:
        rounded_rect(
            BG,
            pygame.Rect(x, y, preview_width, preview_height),
            5
        )

        text(
            "Câmera indisponível",
            (x + 15, y + preview_height // 2 - 8),
            font_small,
            GRAY
        )


def draw_player(width, height):
    y = height - PLAYER_HEIGHT

    pygame.draw.rect(screen, SIDEBAR, (0, y, width, PLAYER_HEIGHT))
    pygame.draw.line(screen, DARK_GRAY, (0, y), (width, y))

    playing = audio.is_playing()
    duration = position = 0

    if selected_song is not None:
        song = songs[selected_song]

        fitted_text(
            song["title"],
            (25, y + 20),
            width // 3 - 50
        )

        fitted_text(
            song["artist"],
            (25, y + 48),
            width // 3 - 50,
            font_small,
            GRAY
        )

        duration = song["duration"]
        position = min(duration, audio.get_position())

    else:
        text("Nenhuma música selecionada", (25, y + 25), font_normal, GRAY)

    center_x, center_y = width // 2, y + 28

    play_rect = pygame.Rect(
        center_x - 22,
        center_y - 22,
        44,
        44
    )

    color = PURPLE_LIGHT if play_rect.collidepoint(pointer_position()) else PURPLE

    pygame.draw.circle(screen, color, (center_x, center_y), 21)

    if playing:
        for offset in (-7, 3):
            rounded_rect(
                WHITE,
                pygame.Rect(
                    center_x + offset,
                    center_y - 9,
                    5,
                    18
                ),
                1
            )

    else:
        pygame.draw.polygon(
            screen,
            WHITE,
            [
                (center_x - 5, center_y - 9),
                (center_x - 5, center_y + 9),
                (center_x + 10, center_y)
            ]
        )

    clickable.append((play_rect, ("play", None)))

    for direction in (-1, 1):
        px = center_x + direction * 60

        rect = pygame.Rect(px - 20, center_y - 20, 40, 40)

        pygame.draw.polygon(
            screen,
            GRAY,
            [
                (px + direction * 7, center_y),
                (px - direction * 5, center_y - 8),
                (px - direction * 5, center_y + 8)
            ]
        )

        pygame.draw.line(
            screen,
            GRAY,
            (px + direction * 10, center_y - 8),
            (px + direction * 10, center_y + 8),
            2
        )

        clickable.append(
            (rect, ("previous" if direction == -1 else "next", None))
        )

    bar_width = min(400, width // 3)
    bar_x = center_x - bar_width // 2
    bar_y = y + 65

    rounded_rect(
        DARK_GRAY,
        pygame.Rect(bar_x, bar_y, bar_width, 5),
        2
    )

    progress = position / duration if duration > 0 else 0

    if progress > 0:
        rounded_rect(
            PURPLE,
            pygame.Rect(bar_x, bar_y, int(bar_width * progress), 5),
            2
        )

    text(
        format_duration(position),
        (bar_x - 48, bar_y - 7),
        font_small,
        GRAY
    )

    text(
        format_duration(duration) if duration else "--:--",
        (bar_x + bar_width + 10, bar_y - 7),
        font_small,
        GRAY
    )

    text("Volume", (width - 180, y + 15), font_small, GRAY)

    button(
        pygame.Rect(width - 180, y + 40, 35, 30),
        "-",
        ("volume", audio.volume - 0.1)
    )

    text(f"{audio.volume:.0%}", (width - 130, y + 44), font_small)

    button(
        pygame.Rect(width - 75, y + 40, 35, 30),
        "+",
        ("volume", audio.volume + 0.1)
    )


def draw_virtual_cursor():
    if virtual_cursor is None:
        return

    color = WHITE if virtual_pinching else PURPLE

    pygame.draw.circle(screen, BG, virtual_cursor, 13)
    pygame.draw.circle(screen, color, virtual_cursor, 10, 3)
    pygame.draw.circle(screen, color, virtual_cursor, 3)


def draw_keyboard_focus():
    if (
        keyboard_focus is not None
        and keyboard_focus < len(clickable)
        and not session.is_playing
    ):
        pygame.draw.rect(
            screen,
            PURPLE_LIGHT,
            clickable[keyboard_focus][0],
            width=2,
            border_radius=8
        )


def handle_key(event):
    global keyboard_focus, camera_visible, landmarks_visible

    key = event.key

    if key == pygame.K_SPACE:
        if session.state == SessionState.MENU:
            toggle_play()
        else:
            toggle_session()

        return

    if session.is_playing:
        if key == pygame.K_ESCAPE:
            pause_session()

        return

    if key == pygame.K_ESCAPE:
        go_back()
        return

    if key == pygame.K_TAB:
        move_focus(-1 if event.mod & pygame.KMOD_SHIFT else 1)
        return

    if key == pygame.K_RETURN:
        if keyboard_focus is not None and keyboard_focus < len(clickable):
            action = clickable[keyboard_focus][1]
            keyboard_focus = None
            handle_action(action)

        elif session.state == SessionState.SETUP:
            start_session()

        elif session.is_paused:
            resume_session()

        else:
            toggle_play()

        return

    directions = {
        pygame.K_LEFT: "SWIPE_LEFT",
        pygame.K_RIGHT: "SWIPE_RIGHT",
        pygame.K_UP: "SWIPE_UP",
        pygame.K_DOWN: "SWIPE_DOWN"
    }

    if session.is_paused:
        if key == pygame.K_o:
            toggle_overlay()
            return

        if session.config.mode != GameMode.FREE and key in directions:
            handle_navigation(directions[key])
            return

    if session.state != SessionState.MENU:
        if key in directions:
            handle_navigation(directions[key])

        return

    if key in directions:
        handle_navigation(directions[key])

    elif key == pygame.K_n:
        next_song(1)

    elif key == pygame.K_p:
        next_song(-1)

    elif key == pygame.K_c:
        camera_visible = not camera_visible

    elif key == pygame.K_m:
        landmarks_visible = not landmarks_visible

    elif key == pygame.K_g:
        handle_action(("vision", None))

    elif key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
        change_volume(audio.volume + 0.1)

    elif key in (pygame.K_MINUS, pygame.K_KP_MINUS):
        change_volume(audio.volume - 0.1)


def handle_events():
    global running, screen, virtual_cursor
    global keyboard_focus, scroll_offset

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

        elif event.type == pygame.VIDEORESIZE:
            screen = pygame.display.set_mode(
                (max(1000, event.w), max(680, event.h)),
                pygame.RESIZABLE
            )

            gesture.reset()

        elif event.type == pygame.MOUSEBUTTONDOWN:
            if event.button == 1 and not session.is_playing:
                virtual_cursor = None
                keyboard_focus = None

                click_at(event.pos)

        elif event.type == pygame.MOUSEWHEEL:
            if session.state == SessionState.MENU and current_section == 1:
                scroll_offset -= event.y * 40

        elif event.type == pygame.KEYDOWN:
            handle_key(event)


def draw_interface(width, height):
    clickable.clear()
    screen.fill(BG)

    if session.state == SessionState.SETUP:
        session_setup.draw(
            screen,
            pygame.Rect(30, 20, width - 60, height - 40),
            songs,
            clickable,
            pointer_position()
        )

    elif session.is_playing or session.is_paused:
        performance.draw(
            screen,
            camera_surface,
            clickable,
            pointer_position()
        )

    else:
        draw_sidebar(width, height)

        pages = {
            0: draw_home,
            1: draw_library,
            4: draw_gestures,
            5: draw_settings
        }

        pages.get(current_section, draw_home)(width, height)

        draw_camera(width, height)
        draw_player(width, height)

        if last_gesture and time.monotonic() - last_gesture_time < 1.5:
            text(
                f"Gesto: {last_gesture}",
                (SIDEBAR_WIDTH + 35, height - PLAYER_HEIGHT - 30),
                font_small,
                PURPLE_LIGHT
            )

    draw_keyboard_focus()

    if time.monotonic() < status_until:
        fitted_text(
            status_message,
            (30, 5),
            width - 60,
            font_small,
            PURPLE_LIGHT
        )

    draw_virtual_cursor()


try:
    while running:
        handle_events()

        if not running:
            break

        width, height = screen.get_size()

        update_camera(width, height)
        draw_interface(width, height)

        pygame.display.flip()
        clock.tick(60)

finally:
    camera.release()
    detector.close()
    player_tracker.close()
    audio.close()
    pygame.quit()

sys.exit()