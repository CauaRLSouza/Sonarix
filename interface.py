
import sys
import time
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


BASE_DIR = Path(__file__).resolve().parent

pygame.init()

screen = pygame.display.set_mode(
    (1280, 720),
    pygame.RESIZABLE
)

pygame.display.set_caption("Sonarix")

clock = pygame.time.Clock()

audio = AudioPlayer()
gesture = GestureController()
navigation = NavigationGestures()

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(
        model_asset_path=str(
            BASE_DIR / "models" / "hand_landmarker.task"
        )
    ),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

detector = vision.HandLandmarker.create_from_options(options)

camera = cv2.VideoCapture(0)

camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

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
    "Início",
    "Biblioteca",
    "Modo livre",
    "Cooperativo",
    "Gestos",
    "Configurações"
]

songs = load_songs()

current_section = 0
selected_song = None
scroll_offset = 0
section_history = []

camera_visible = True
landmarks_visible = True
vision_enabled = True

camera_surface = None
last_timestamp = -1
last_camera_update = 0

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

    pygame.draw.rect(
        screen,
        color,
        rect,
        border_radius=radius
    )


def pointer_position():

    if virtual_cursor is not None:
        return virtual_cursor

    return pygame.mouse.get_pos()


def button(rect, label, action, active=False, primary=False):

    hovered = rect.collidepoint(pointer_position())

    if primary:
        color = PURPLE
    elif active:
        color = PURPLE_DARK
    elif hovered:
        color = HOVER
    else:
        color = PANEL

    rounded_rect(color, rect)

    label_surface = font_normal.render(
        label,
        True,
        PURPLE_LIGHT if active else WHITE
    )

    screen.blit(
        label_surface,
        label_surface.get_rect(center=rect.center)
    )

    clickable.append((rect, action))


def notify(message):

    global status_message
    global status_until

    status_message = message
    status_until = time.monotonic() + 3


def change_section(index, remember=True):

    global current_section
    global scroll_offset

    index %= len(sections)

    if index == current_section:
        return

    if remember:
        section_history.append(current_section)

    current_section = index
    scroll_offset = 0


def go_back():

    if section_history:
        change_section(section_history.pop(), False)
    else:
        change_section(0, False)


def start_song(index):

    global selected_song
    global virtual_cursor

    if not songs:
        notify("Nenhuma música disponível")
        return

    index %= len(songs)

    try:

        audio.play(str(songs[index]["path"]))

        selected_song = index

        gesture.reset()
        navigation.reset()

        virtual_cursor = None

    except Exception as error:

        notify(f"Erro ao reproduzir: {error}")


def toggle_play():

    global virtual_cursor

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

    gesture.reset()
    navigation.reset()

    virtual_cursor = None


def next_song(direction):

    if not songs:
        return

    if selected_song is None:
        start_song(0)
    else:
        start_song(selected_song + direction)


def refresh_library():

    global songs
    global selected_song
    global scroll_offset

    current_path = None

    if selected_song is not None:
        current_path = str(songs[selected_song]["path"])

    songs = load_songs()

    selected_song = None

    if current_path is not None:

        for i, song in enumerate(songs):

            if str(song["path"]) == current_path:

                selected_song = i
                break

        if selected_song is None:
            audio.stop()

    scroll_offset = 0

    notify("Biblioteca atualizada")


def change_volume(value):

    audio.set_volume(value)


def handle_action(action):

    global camera_visible
    global landmarks_visible
    global vision_enabled
    global virtual_cursor

    kind, value = action

    if kind == "section":

        change_section(value)

    elif kind == "song":

        start_song(value)

    elif kind == "refresh":

        refresh_library()

    elif kind == "play":

        toggle_play()

    elif kind == "next":

        next_song(1)

    elif kind == "previous":

        next_song(-1)

    elif kind == "volume":

        change_volume(value)

    elif kind == "camera":

        camera_visible = not camera_visible

    elif kind == "landmarks":

        landmarks_visible = not landmarks_visible

    elif kind == "vision":

        vision_enabled = not vision_enabled

        gesture.reset()
        navigation.reset()

        virtual_cursor = None

    elif kind == "back":

        go_back()


def click_at(position):

    for rect, action in reversed(clickable):

        if rect.collidepoint(position):

            handle_action(action)
            return


def handle_navigation(action):

    global last_gesture
    global last_gesture_time

    labels = {
        "SWIPE_LEFT": "Esquerda",
        "SWIPE_RIGHT": "Direita",
        "SWIPE_UP": "Cima",
        "SWIPE_DOWN": "Baixo",
        "BACK": "Voltar",
        "PLAY": "Reproduzir"
    }

    last_gesture = labels.get(action, action)
    last_gesture_time = time.monotonic()

    if action in ("SWIPE_LEFT", "SWIPE_UP"):

        change_section(current_section - 1)

    elif action in ("SWIPE_RIGHT", "SWIPE_DOWN"):

        change_section(current_section + 1)

    elif action == "BACK":

        go_back()

    elif action == "PLAY":

        toggle_play()


def update_camera(width, height):

    global camera_surface
    global last_timestamp
    global last_camera_update
    global virtual_cursor
    global virtual_pinching

    now = time.monotonic()

    if now - last_camera_update < 1 / 30:
        return

    last_camera_update = now

    if not camera.isOpened():

        virtual_cursor = None
        return

    if not vision_enabled and not camera_visible:

        virtual_cursor = None
        return

    success, frame = camera.read()

    if not success:

        virtual_cursor = None

        gesture.reset()
        navigation.update(None)

        return

    frame = cv2.resize(frame, (640, 480))

    display = cv2.flip(frame, 1)

    playing = audio.is_playing()

    hand = None

    if vision_enabled:

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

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

        if result.hand_landmarks:

            hand = result.hand_landmarks[0]

            if landmarks_visible:

                for point in hand:

                    x = 639 - int(point.x * 640)
                    y = int(point.y * 480)

                    cv2.circle(
                        display,
                        (x, y),
                        4,
                        (180, 100, 255),
                        -1
                    )

    if playing or not vision_enabled:

        virtual_cursor = None
        virtual_pinching = False

        gesture.reset()

        navigation.update(None, enabled=False)

    elif hand is not None:

        action = navigation.update(hand)

        if action:

            handle_navigation(action)

            virtual_cursor = None
            virtual_pinching = False

            gesture.reset()

        else:

            cursor = gesture.update(
                hand,
                width,
                height
            )

            if cursor["active"]:

                virtual_cursor = (
                    cursor["x"],
                    cursor["y"]
                )

                virtual_pinching = cursor["pinching"]

            else:

                virtual_cursor = None
                virtual_pinching = False

            if cursor["click"]:

                click_at(
                    (cursor["x"], cursor["y"])
                )

    else:

        virtual_cursor = None
        virtual_pinching = False

        gesture.reset()

        navigation.update(None)

    if camera_visible:

        display = cv2.cvtColor(
            display,
            cv2.COLOR_BGR2RGB
        )

        camera_surface = pygame.image.frombuffer(
            display.tobytes(),
            (640, 480),
            "RGB"
        )


def draw_logo():

    x = 30
    y = 38

    heights = [14, 25, 38, 25, 14]

    for i, height in enumerate(heights):

        rounded_rect(
            PURPLE,
            pygame.Rect(
                x + i * 7,
                y + (38 - height) // 2,
                4,
                height
            ),
            2
        )

    text("SONARIX", (75, 36), font_logo)

    text(
        "MUSIC IN MOTION",
        (31, 88),
        font_small,
        GRAY
    )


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

            rounded_rect(
                PURPLE_DARK if active else HOVER,
                rect,
                9
            )

        if active:

            rounded_rect(
                PURPLE,
                pygame.Rect(
                    rect.x,
                    rect.y + 8,
                    4,
                    rect.height - 16
                ),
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
        "SONARIX 0.2",
        (30, height - PLAYER_HEIGHT - 35),
        font_small,
        GRAY
    )


def draw_home(width, height):

    x = SIDEBAR_WIDTH + 35
    available = width - x - 35

    text(
        "Bem-vindo ao Sonarix",
        (x, 35),
        font_title
    )

    text(
        "Transforme seus movimentos em música.",
        (x, 85),
        font_normal,
        GRAY
    )

    banner = pygame.Rect(x, 130, available, 180)

    rounded_rect(PURPLE_DARK, banner, 18)

    text(
        "Sua música. Seus movimentos.",
        (x + 25, 153),
        font_subtitle,
        PURPLE_LIGHT
    )

    text(
        "Toque instrumentos virtuais sem precisar",
        (x + 25, 195)
    )

    text(
        "de instrumentos físicos.",
        (x + 25, 222)
    )

    button(
        pygame.Rect(x + 25, 257, 180, 38),
        "Explorar biblioteca",
        ("section", 1),
        primary=True
    )

    text(
        "Escolha como tocar",
        (x, 340),
        font_subtitle
    )

    cards = [
        ("Livre", "Toque sem restrições.", 2),
        ("Guiado", "Acompanhe a música.", 1),
        ("Assistido", "Concentre-se no ritmo.", 1)
    ]

    gap = 15

    card_width = (available - gap * 2) // 3

    for i, (title, description, section) in enumerate(cards):

        rect = pygame.Rect(
            x + i * (card_width + gap),
            385,
            card_width,
            145
        )

        hovered = rect.collidepoint(pointer_position())

        rounded_rect(
            HOVER if hovered else PANEL,
            rect,
            14
        )

        text(
            title,
            (rect.x + 15, rect.y + 18),
            font_subtitle,
            PURPLE_LIGHT
        )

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

        clickable.append((rect, ("section", section)))


def draw_library(width, height):

    global scroll_offset

    x = SIDEBAR_WIDTH + 35
    available = width - x - 35

    text("Biblioteca musical", (x, 35), font_title)

    text(
        f"{len(songs)} músicas disponíveis",
        (x, 85),
        font_normal,
        GRAY
    )

    button(
        pygame.Rect(width - 175, 45, 140, 38),
        "Atualizar",
        ("refresh", None)
    )

    row_height = 80
    list_top = 135
    list_bottom = height - PLAYER_HEIGHT - 15

    if camera_visible:
        list_bottom -= 180

    max_scroll = max(
        0,
        len(songs) * row_height - (list_bottom - list_top)
    )

    scroll_offset = max(
        0,
        min(scroll_offset, max_scroll)
    )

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

        rounded_rect(
            PURPLE_DARK if active
            else HOVER if hovered
            else PANEL,
            rect,
            10
        )

        cover = pygame.Rect(
            rect.x + 10,
            rect.y + 9,
            50,
            50
        )

        rounded_rect(PURPLE_DARK, cover, 8)

        text(
            "\u266b",
            (cover.x + 15, cover.y + 6),
            font_logo,
            PURPLE_LIGHT
        )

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
                    12 * abs(
                        __import__("math").sin(
                            time.monotonic() * 6 + j
                        )
                    )
                )

                rounded_rect(
                    PURPLE_LIGHT,
                    pygame.Rect(
                        rect.right - 43 + j * 7,
                        rect.centery - bar_height // 2,
                        4,
                        bar_height
                    ),
                    2
                )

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

        text(
            "Nenhuma música encontrada.",
            (x, 160),
            font_normal,
            GRAY
        )


def draw_gestures(width, height):

    x = SIDEBAR_WIDTH + 35

    text("Controles gestuais", (x, 35), font_title)

    text(
        "Controle o Sonarix sem tocar no computador.",
        (x, 85),
        font_normal,
        GRAY
    )

    controls = [
        ("Indicador estendido", "Mover o cursor virtual"),
        ("Pinça", "Selecionar"),
        ("Flick para esquerda ou cima", "Seção anterior"),
        ("Flick para direita ou baixo", "Próxima seção"),
        ("V de voltar", "Voltar à seção anterior"),
        ("Palma aberta seguida de punho", "Reproduzir ou retomar")
    ]

    available = width - x - 35

    if camera_visible:
        available -= 220

    for i, (name, description) in enumerate(controls):

        rect = pygame.Rect(
            x,
            130 + i * 63,
            available,
            55
        )

        rounded_rect(PANEL, rect, 8)

        text(
            name,
            (rect.x + 15, rect.y + 5),
            font_normal,
            PURPLE_LIGHT
        )

        text(
            description,
            (rect.x + 15, rect.y + 29),
            font_small,
            GRAY
        )


def draw_settings(width, height):

    x = SIDEBAR_WIDTH + 35

    text("Configurações", (x, 35), font_title)

    settings = [
        ("Reconhecimento gestual", vision_enabled, "vision"),
        ("Prévia da câmera", camera_visible, "camera"),
        ("Landmarks das mãos", landmarks_visible, "landmarks")
    ]

    available = width - x - 35

    for i, (name, enabled, action) in enumerate(settings):

        rect = pygame.Rect(
            x,
            130 + i * 75,
            available,
            60
        )

        rounded_rect(PANEL, rect, 10)

        text(
            name,
            (rect.x + 20, rect.y + 18)
        )

        button(
            pygame.Rect(
                rect.right - 130,
                rect.y + 10,
                110,
                40
            ),
            "Ativado" if enabled else "Desativado",
            (action, None),
            active=enabled
        )

    text(
        "Volume",
        (x, 375),
        font_subtitle
    )

    button(
        pygame.Rect(x, 415, 50, 40),
        "-",
        ("volume", audio.volume - 0.1)
    )

    text(
        f"{audio.volume:.0%}",
        (x + 70, 423)
    )

    button(
        pygame.Rect(x + 140, 415, 50, 40),
        "+",
        ("volume", audio.volume + 0.1)
    )


def draw_placeholder(width, height):

    x = SIDEBAR_WIDTH + 35

    text(
        sections[current_section],
        (x, 35),
        font_title
    )

    rect = pygame.Rect(
        x,
        130,
        width - x - 35,
        180
    )

    rounded_rect(PANEL, rect, 14)

    text(
        "Em desenvolvimento",
        (rect.x + 25, rect.y + 25),
        font_subtitle,
        PURPLE_LIGHT
    )

    text(
        "Esta seção será implementada em breve.",
        (rect.x + 25, rect.y + 70),
        font_normal,
        GRAY
    )


def draw_camera(width, height):

    if not camera_visible:
        return

    preview_width = 200
    preview_height = 150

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

    label = "Gestos bloqueados" if audio.is_playing() else (
        "Visão ativa" if active else "Visão desativada"
    )

    text(
        label,
        (x + 20, y - 23),
        font_small,
        GRAY
    )

    close_rect = pygame.Rect(
        x + preview_width - 23,
        y - 26,
        23,
        23
    )

    text(
        "×",
        (close_rect.x + 5, close_rect.y),
        font_normal,
        GRAY
    )

    clickable.append((container, ("noop", None)))
    clickable.append((close_rect, ("camera", None)))

    if camera_surface is not None:

        preview = pygame.transform.smoothscale(
            camera_surface,
            (preview_width, preview_height)
        )

        screen.blit(preview, (x, y))

    else:

        rounded_rect(
            BG,
            pygame.Rect(
                x,
                y,
                preview_width,
                preview_height
            ),
            5
        )

        text(
            "Câmera indisponível",
            (x + 15, y + 65),
            font_small,
            GRAY
        )


def draw_player(width, height):

    y = height - PLAYER_HEIGHT

    pygame.draw.rect(
        screen,
        SIDEBAR,
        (0, y, width, PLAYER_HEIGHT)
    )

    pygame.draw.line(
        screen,
        DARK_GRAY,
        (0, y),
        (width, y)
    )

    playing = audio.is_playing()

    duration = 0
    position = 0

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

        position = min(
            duration,
            audio.get_position()
        )

    else:

        text(
            "Nenhuma música selecionada",
            (25, y + 25),
            font_normal,
            GRAY
        )

    center_x = width // 2
    center_y = y + 28

    play_rect = pygame.Rect(
        center_x - 22,
        center_y - 22,
        44,
        44
    )

    pygame.draw.circle(
        screen,
        PURPLE_LIGHT if play_rect.collidepoint(pointer_position())
        else PURPLE,
        (center_x, center_y),
        21
    )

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

        rect = pygame.Rect(
            px - 20,
            center_y - 20,
            40,
            40
        )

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
            (
                rect,
                ("previous" if direction == -1 else "next", None)
            )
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
            pygame.Rect(
                bar_x,
                bar_y,
                int(bar_width * progress),
                5
            ),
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

    text(
        "Volume",
        (width - 180, y + 15),
        font_small,
        GRAY
    )

    button(
        pygame.Rect(width - 180, y + 40, 35, 30),
        "-",
        ("volume", audio.volume - 0.1)
    )

    text(
        f"{audio.volume:.0%}",
        (width - 130, y + 44),
        font_small
    )

    button(
        pygame.Rect(width - 75, y + 40, 35, 30),
        "+",
        ("volume", audio.volume + 0.1)
    )


def draw_virtual_cursor():

    if virtual_cursor is None:
        return

    x, y = virtual_cursor

    color = WHITE if virtual_pinching else PURPLE

    pygame.draw.circle(
        screen,
        BG,
        (x, y),
        13
    )

    pygame.draw.circle(
        screen,
        color,
        (x, y),
        10,
        3
    )

    pygame.draw.circle(
        screen,
        color,
        (x, y),
        3
    )


try:

    while running:

        width, height = screen.get_size()

        for event in pygame.event.get():

            if event.type == pygame.QUIT:

                running = False

            elif event.type == pygame.VIDEORESIZE:

                screen = pygame.display.set_mode(
                    (
                        max(1000, event.w),
                        max(680, event.h)
                    ),
                    pygame.RESIZABLE
                )

                gesture.reset()

            elif event.type == pygame.MOUSEBUTTONDOWN:

                if event.button == 1:

                    virtual_cursor = None

                    click_at(event.pos)

            elif event.type == pygame.MOUSEWHEEL:

                if current_section == 1:

                    scroll_offset -= event.y * 40

            elif event.type == pygame.KEYDOWN:

                if event.key == pygame.K_ESCAPE:

                    go_back()

                elif event.key == pygame.K_SPACE:

                    toggle_play()

                elif event.key == pygame.K_RIGHT:

                    change_section(current_section + 1)

                elif event.key == pygame.K_LEFT:

                    change_section(current_section - 1)

                elif event.key == pygame.K_UP:

                    if current_section == 1:
                        scroll_offset -= 40
                    else:
                        change_section(current_section - 1)

                elif event.key == pygame.K_DOWN:

                    if current_section == 1:
                        scroll_offset += 40
                    else:
                        change_section(current_section + 1)

                elif event.key == pygame.K_RETURN:

                    toggle_play()

                elif event.key == pygame.K_n:

                    next_song(1)

                elif event.key == pygame.K_p:

                    next_song(-1)

                elif event.key == pygame.K_c:

                    camera_visible = not camera_visible

                elif event.key == pygame.K_m:

                    landmarks_visible = not landmarks_visible

                elif event.key == pygame.K_g:

                    handle_action(("vision", None))

                elif event.key in (
                    pygame.K_PLUS,
                    pygame.K_EQUALS,
                    pygame.K_KP_PLUS
                ):

                    change_volume(audio.volume + 0.1)

                elif event.key in (
                    pygame.K_MINUS,
                    pygame.K_KP_MINUS
                ):

                    change_volume(audio.volume - 0.1)

        width, height = screen.get_size()

        update_camera(width, height)

        clickable.clear()

        screen.fill(BG)

        draw_sidebar(width, height)

        if current_section == 0:

            draw_home(width, height)

        elif current_section == 1:

            draw_library(width, height)

        elif current_section == 4:

            draw_gestures(width, height)

        elif current_section == 5:

            draw_settings(width, height)

        else:

            draw_placeholder(width, height)

        draw_camera(width, height)

        draw_player(width, height)

        if time.monotonic() - last_gesture_time < 1.5:

            text(
                f"Gesto: {last_gesture}",
                (SIDEBAR_WIDTH + 35, height - PLAYER_HEIGHT - 30),
                font_small,
                PURPLE_LIGHT
            )

        if time.monotonic() < status_until:

            fitted_text(
                status_message,
                (SIDEBAR_WIDTH + 35, 8),
                width - SIDEBAR_WIDTH - 70,
                font_small,
                PURPLE_LIGHT
            )

        draw_virtual_cursor()

        pygame.display.flip()

        clock.tick(60)

finally:

    camera.release()

    detector.close()

    audio.close()

    pygame.quit()

sys.exit()
