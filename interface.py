
import pygame
import sys

from music_library import load_songs, format_duration


pygame.init()

WIDTH = 1280
HEIGHT = 720
FPS = 60

screen = pygame.display.set_mode(
    (WIDTH, HEIGHT),
    pygame.RESIZABLE
)

pygame.display.set_caption("Sonarix")

clock = pygame.time.Clock()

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

SIDEBAR_WIDTH = 240
PLAYER_HEIGHT = 100

font_logo = pygame.font.SysFont(
    "Segoe UI", 30, bold=True
)

font_title = pygame.font.SysFont(
    "Segoe UI", 32, bold=True
)

font_subtitle = pygame.font.SysFont(
    "Segoe UI", 21, bold=True
)

font_normal = pygame.font.SysFont(
    "Segoe UI", 17
)

font_small = pygame.font.SysFont(
    "Segoe UI", 14
)

sections = [
    "Inicio",
    "Biblioteca",
    "Modo livre",
    "Cooperativo",
    "Gestos",
    "Configuracoes"
]

songs = load_songs()

current_section = 0
selected_song = None
scroll_offset = 0

clickable = []


def text(
    content,
    position,
    font=font_normal,
    color=WHITE
):

    surface = font.render(
        str(content),
        True,
        color
    )

    screen.blit(surface, position)

    return surface.get_rect(
        topleft=position
    )


def rounded_rect(
    color,
    rect,
    radius=12
):

    pygame.draw.rect(
        screen,
        color,
        rect,
        border_radius=radius
    )


def button(
    rect,
    label,
    action,
    active=False,
    primary=False
):

    hovered = rect.collidepoint(
        pygame.mouse.get_pos()
    )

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
        label_surface.get_rect(
            center=rect.center
        )
    )

    clickable.append(
        (rect, action)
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

    text(
        "SONARIX",
        (75, 36),
        font_logo
    )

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
        (
            0,
            0,
            SIDEBAR_WIDTH,
            height - PLAYER_HEIGHT
        )
    )

    draw_logo()

    text(
        "MENU",
        (30, 139),
        font_small,
        GRAY
    )

    for i, section in enumerate(sections):

        rect = pygame.Rect(
            15,
            175 + i * 54,
            SIDEBAR_WIDTH - 30,
            45
        )

        active = i == current_section

        hovered = rect.collidepoint(
            pygame.mouse.get_pos()
        )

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

        clickable.append(
            (rect, ("section", i))
        )

    text(
        "SONARIX 0.1",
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
        "Transforme seus movimentos em musica.",
        (x, 85),
        font_normal,
        GRAY
    )

    banner = pygame.Rect(
        x,
        130,
        available,
        180
    )

    rounded_rect(
        PURPLE_DARK,
        banner,
        18
    )

    text(
        "Sua musica. Seus movimentos.",
        (x + 25, 153),
        font_subtitle,
        PURPLE_LIGHT
    )

    text(
        "Toque instrumentos virtuais sem precisar",
        (x + 25, 195),
        font_normal
    )

    text(
        "de instrumentos fisicos.",
        (x + 25, 222),
        font_normal
    )

    button(
        pygame.Rect(
            x + 25,
            257,
            170,
            38
        ),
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
        (
            "Livre",
            "Toque sem restricoes.",
            2
        ),
        (
            "Guiado",
            "Aprenda acompanhando a musica.",
            1
        ),
        (
            "Assistido",
            "Concentre-se no ritmo.",
            1
        )
    ]

    gap = 15

    card_width = (
        available - gap * 2
    ) // 3

    for i, (title, description, section) in enumerate(cards):

        rect = pygame.Rect(
            x + i * (card_width + gap),
            385,
            card_width,
            155
        )

        hovered = rect.collidepoint(
            pygame.mouse.get_pos()
        )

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

        text(
            description,
            (rect.x + 15, rect.y + 60),
            font_small,
            GRAY
        )

        text(
            "Explorar",
            (rect.x + 15, rect.bottom - 35),
            font_normal,
            PURPLE_LIGHT
        )

        clickable.append(
            (rect, ("section", section))
        )


def draw_library(width, height):

    global scroll_offset

    x = SIDEBAR_WIDTH + 35
    available = width - x - 35

    text(
        "Biblioteca musical",
        (x, 35),
        font_title
    )

    text(
        f"{len(songs)} musicas disponiveis",
        (x, 85),
        font_normal,
        GRAY
    )

    button(
        pygame.Rect(
            width - 175,
            45,
            140,
            38
        ),
        "Atualizar",
        ("refresh", None)
    )

    row_height = 80
    list_top = 135
    list_bottom = height - PLAYER_HEIGHT - 15

    max_scroll = max(
        0,
        len(songs) * row_height
        - (list_bottom - list_top)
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

        if (
            rect.bottom <= list_top
            or rect.top >= list_bottom
        ):
            continue

        active = selected_song == i

        hovered = rect.collidepoint(
            pygame.mouse.get_pos()
        )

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

        rounded_rect(
            PURPLE_DARK,
            cover,
            8
        )

        text(
            "\u266b",
            (cover.x + 15, cover.y + 6),
            font_logo,
            PURPLE_LIGHT
        )

        text(
            song["title"],
            (rect.x + 75, rect.y + 10),
            font_normal
        )

        text(
            song["artist"],
            (rect.x + 75, rect.y + 37),
            font_small,
            GRAY
        )

        text(
            format_duration(song["duration"]),
            (rect.right - 105, rect.y + 23),
            font_small,
            GRAY
        )

        pygame.draw.polygon(
            screen,
            PURPLE_LIGHT,
            [
                (rect.right - 40, rect.y + 23),
                (rect.right - 40, rect.y + 45),
                (rect.right - 23, rect.y + 34)
            ]
        )

        visible_rect = rect.clip(
            screen.get_clip()
        )

        clickable.append(
            (visible_rect, ("song", i))
        )

    screen.set_clip(old_clip)

    if not songs:

        text(
            "Nenhuma musica encontrada.",
            (x, 160),
            font_normal,
            GRAY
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

    rounded_rect(
        PANEL,
        rect,
        14
    )

    text(
        "Em desenvolvimento",
        (rect.x + 25, rect.y + 25),
        font_subtitle,
        PURPLE_LIGHT
    )

    text(
        "Esta secao sera implementada em breve.",
        (rect.x + 25, rect.y + 70),
        font_normal,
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

    if selected_song is not None:

        song = songs[selected_song]

        text(
            song["title"],
            (25, y + 20),
            font_normal
        )

        text(
            song["artist"],
            (25, y + 48),
            font_small,
            GRAY
        )

        duration = format_duration(
            song["duration"]
        )

    else:

        text(
            "Nenhuma musica selecionada",
            (25, y + 25),
            font_normal,
            GRAY
        )

        duration = "--:--"

    center_x = width // 2
    center_y = y + 28

    pygame.draw.circle(
        screen,
        PURPLE,
        (center_x, center_y),
        20
    )

    pygame.draw.polygon(
        screen,
        WHITE,
        [
            (center_x - 5, center_y - 9),
            (center_x - 5, center_y + 9),
            (center_x + 10, center_y)
        ]
    )

    for direction in [-1, 1]:

        px = center_x + direction * 60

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

    bar_width = min(
        400,
        width // 3
    )

    bar_x = center_x - bar_width // 2
    bar_y = y + 65

    rounded_rect(
        DARK_GRAY,
        pygame.Rect(
            bar_x,
            bar_y,
            bar_width,
            4
        ),
        2
    )

    text(
        "00:00",
        (bar_x - 45, bar_y - 7),
        font_small,
        GRAY
    )

    text(
        duration,
        (bar_x + bar_width + 10, bar_y - 7),
        font_small,
        GRAY
    )


def handle_action(action):

    global current_section
    global selected_song
    global scroll_offset
    global songs

    kind, value = action

    if kind == "section":

        current_section = value
        scroll_offset = 0

    elif kind == "song":

        selected_song = value

    elif kind == "refresh":

        songs = load_songs()

        selected_song = None
        scroll_offset = 0


running = True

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

        elif event.type == pygame.MOUSEBUTTONDOWN:

            if event.button == 1:

                for rect, action in reversed(clickable):

                    if rect.collidepoint(event.pos):

                        handle_action(action)
                        break

        elif event.type == pygame.MOUSEWHEEL:

            if current_section == 1:

                scroll_offset -= event.y * 40

        elif event.type == pygame.KEYDOWN:

            if event.key == pygame.K_ESCAPE:

                current_section = 0
                scroll_offset = 0

            elif event.key == pygame.K_RIGHT:

                current_section = (
                    current_section + 1
                ) % len(sections)

                scroll_offset = 0

            elif event.key == pygame.K_LEFT:

                current_section = (
                    current_section - 1
                ) % len(sections)

                scroll_offset = 0

            elif event.key == pygame.K_UP:

                scroll_offset -= 40

            elif event.key == pygame.K_DOWN:

                scroll_offset += 40

    width, height = screen.get_size()

    clickable.clear()

    screen.fill(BG)

    draw_sidebar(width, height)

    if current_section == 0:

        draw_home(width, height)

    elif current_section == 1:

        draw_library(width, height)

    else:

        draw_placeholder(width, height)

    draw_player(width, height)

    pygame.display.flip()

    clock.tick(FPS)

pygame.quit()

sys.exit()
