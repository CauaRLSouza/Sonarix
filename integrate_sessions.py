
from pathlib import Path
import re


path = Path(__file__).resolve().parent / "interface.py"

source = path.read_text(encoding="utf-8-sig")


def replace(old, new):

    global source

    if source.count(old) != 1:
        raise RuntimeError(
            f"Trecho não encontrado ou duplicado:\n{old[:150]}"
        )

    source = source.replace(old, new, 1)


def replace_function(name, new):

    global source

    pattern = (
        rf"(?ms)^def {name}\(.*?"
        rf"(?=^def |\Z)"
    )

    source, count = re.subn(
        pattern,
        lambda match: new.strip() + "\n\n\n",
        source,
        count=1
    )

    if count != 1:
        raise RuntimeError(
            f"Função não encontrada: {name}"
        )


replace(
    "from navigation_gestures import NavigationGestures",
    """from navigation_gestures import NavigationGestures
from session import (
    GameMode,
    Participants,
    SessionState,
    SessionManager
)
from session_setup import SessionSetup
from performance import PerformanceScreen"""
)

replace(
    "navigation = NavigationGestures()",
    """navigation = NavigationGestures()

session = SessionManager()
session_setup = SessionSetup(session)
performance = PerformanceScreen(session)

keyboard_focus = None"""
)

replace_function(
    "go_back",
    """
def reset_controls():

    global virtual_cursor, virtual_pinching, keyboard_focus

    gesture.reset()
    navigation.reset()

    virtual_cursor = None
    virtual_pinching = False
    keyboard_focus = None

    clickable.clear()


def open_session(mode, cooperative=False):

    if session.open_setup(mode):

        audio.stop()
        session_setup.reset()

        if cooperative:
            session.config.participants = (
                Participants.COOPERATIVE
            )

        reset_controls()


def start_session():

    if session.state != SessionState.SETUP:
        return

    if not session.config.is_valid():
        notify("Selecione uma música")
        return

    try:

        audio.stop()

        if session.config.song_path:
            audio.play(session.config.song_path)

        session.start()
        reset_controls()

    except Exception as error:

        audio.stop()
        notify(f"Erro ao iniciar sessão: {error}")


def pause_session():

    if session.pause():

        audio.pause()
        reset_controls()


def resume_session():

    if session.resume():

        audio.resume()
        reset_controls()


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
    reset_controls()


def go_back():

    if session.is_playing:
        return

    if session.back():

        audio.stop()
        reset_controls()
"""
)

replace(
    """    if kind == "section":

        change_section(value)""",
    """    if session.is_playing:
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

        if kind == "session_resume":
            resume_session()

        elif kind == "session_finish":
            finish_session()

        elif kind == "setup_back":
            go_back()

        return

    if kind == "open_setup":

        open_session(value)

    elif kind == "section":

        if value == 2:
            open_session(GameMode.FREE)

        elif value == 3:
            open_session(GameMode.FREE, True)

        else:
            change_section(value)"""
)

replace_function(
    "handle_navigation",
    """
def handle_navigation(action):

    global last_gesture
    global last_gesture_time
    global scroll_offset

    last_gesture = {
        "SWIPE_LEFT": "Esquerda",
        "SWIPE_RIGHT": "Direita",
        "SWIPE_UP": "Cima",
        "SWIPE_DOWN": "Baixo",
        "BACK": "Voltar",
        "PLAY": "Reproduzir"
    }.get(action, action)

    last_gesture_time = time.monotonic()

    if action == "BACK":

        go_back()

    elif action == "PLAY":

        if session.state != SessionState.MENU:
            toggle_session()
        else:
            toggle_play()

    elif session.state == SessionState.MENU:

        available = [0, 1, 4, 5]

        if action in ("SWIPE_LEFT", "SWIPE_RIGHT"):

            index = (
                available.index(current_section)
                if current_section in available
                else 0
            )

            direction = (
                -1 if action == "SWIPE_LEFT" else 1
            )

            change_section(
                available[
                    (index + direction) % len(available)
                ]
            )

        elif current_section == 1:

            if action == "SWIPE_UP":
                scroll_offset -= 80

            elif action == "SWIPE_DOWN":
                scroll_offset += 80
"""
)

replace(
    "    playing = audio.is_playing()\n\n    hand = None",
    """    playing = session.is_playing or (
        session.state == SessionState.MENU
        and audio.is_playing()
    )

    hand = None"""
)

replace(
    """    if not vision_enabled and not camera_visible:

        virtual_cursor = None
        return""",
    """    in_performance = (
        session.is_playing or session.is_paused
    )

    preview_enabled = (
        session.config.camera_visible
        if in_performance
        else camera_visible
    )

    if (
        not vision_enabled
        and not preview_enabled
        and not in_performance
    ):

        virtual_cursor = None
        return"""
)

replace(
    """            if landmarks_visible:

                for point in hand:""",
    """            show_points = (
                session.config.landmarks_visible
                if in_performance
                else landmarks_visible
            )

            if show_points:

                for point in hand:"""
)

replace(
    """    if camera_visible:

        display = cv2.cvtColor(""",
    """    if preview_enabled:

        display = cv2.cvtColor("""
)

replace(
    '        clickable.append((rect, ("section", section)))',
    """        modes = [
            GameMode.FREE,
            GameMode.GUIDED,
            GameMode.ASSISTED
        ]

        clickable.append(
            (rect, ("open_setup", modes[i]))
        )"""
)

event_start = source.index(
    "        for event in pygame.event.get():"
)

event_end = source.index(
    "        width, height = screen.get_size()"
    "\\n\\n        update_camera".replace("\\n", "\n"),
    event_start
)

events = """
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

                if event.button == 1 and not session.is_playing:

                    virtual_cursor = None
                    keyboard_focus = None

                    click_at(event.pos)

            elif event.type == pygame.MOUSEWHEEL:

                if (
                    session.state == SessionState.MENU
                    and current_section == 1
                ):

                    scroll_offset -= event.y * 40

            elif event.type == pygame.KEYDOWN:

                if event.key == pygame.K_SPACE:

                    if session.state == SessionState.MENU:
                        toggle_play()
                    else:
                        toggle_session()

                elif session.is_playing:

                    if event.key == pygame.K_ESCAPE:
                        pause_session()

                    elif event.key == pygame.K_c:
                        session.config.camera_visible = (
                            not session.config.camera_visible
                        )

                    elif event.key == pygame.K_m:
                        session.config.landmarks_visible = (
                            not session.config.landmarks_visible
                        )

                elif event.key == pygame.K_ESCAPE:

                    go_back()

                elif event.key == pygame.K_TAB:

                    if clickable:

                        direction = (
                            -1
                            if event.mod & pygame.KMOD_SHIFT
                            else 1
                        )

                        if keyboard_focus is None:
                            keyboard_focus = 0
                        else:
                            keyboard_focus = (
                                keyboard_focus + direction
                            ) % len(clickable)

                elif event.key == pygame.K_RETURN:

                    if (
                        keyboard_focus is not None
                        and keyboard_focus < len(clickable)
                    ):

                        action = clickable[keyboard_focus][1]
                        handle_action(action)

                        keyboard_focus = None

                    elif session.state == SessionState.SETUP:
                        start_session()

                    elif session.is_paused:
                        resume_session()

                    else:
                        toggle_play()

                elif session.state != SessionState.MENU:

                    if clickable and event.key in (
                        pygame.K_LEFT,
                        pygame.K_RIGHT,
                        pygame.K_UP,
                        pygame.K_DOWN
                    ):

                        direction = (
                            -1
                            if event.key in (
                                pygame.K_LEFT,
                                pygame.K_UP
                            )
                            else 1
                        )

                        if keyboard_focus is None:
                            keyboard_focus = 0
                        else:
                            keyboard_focus = (
                                keyboard_focus + direction
                            ) % len(clickable)

                elif event.key == pygame.K_LEFT:

                    handle_navigation("SWIPE_LEFT")

                elif event.key == pygame.K_RIGHT:

                    handle_navigation("SWIPE_RIGHT")

                elif event.key == pygame.K_UP:

                    handle_navigation("SWIPE_UP")

                elif event.key == pygame.K_DOWN:

                    handle_navigation("SWIPE_DOWN")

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

"""

source = (
    source[:event_start]
    + events.lstrip("\n")
    + "\n"
    + source[event_end:]
)

draw_start = source.index(
    "        draw_sidebar(width, height)",
    source.index("try:\n\n    while running:")
)

draw_end = source.index(
    "        if time.monotonic() < status_until:",
    draw_start
)

drawing = """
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

        if (
            keyboard_focus is not None
            and keyboard_focus < len(clickable)
            and not session.is_playing
        ):

            rect = clickable[keyboard_focus][0]

            pygame.draw.rect(
                screen,
                PURPLE_LIGHT,
                rect,
                width=2,
                border_radius=8
            )

"""

source = (
    source[:draw_start]
    + drawing.lstrip("\n")
    + "\n"
    + source[draw_end:]
)

compile(source, str(path), "exec")

path.write_text(source, encoding="utf-8")

print("Integração concluída.")
