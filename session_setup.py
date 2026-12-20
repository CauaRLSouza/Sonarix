
import pygame

from session import GameMode, Instrument, Participants


class SessionSetup:

    def __init__(self, manager):

        self.manager = manager
        self.song_index = -1

        self.bg = (16, 18, 24)
        self.panel = (29, 32, 42)
        self.hover = (40, 43, 56)
        self.purple = (139, 92, 246)
        self.purple_dark = (45, 34, 70)
        self.purple_light = (196, 181, 253)
        self.white = (242, 242, 247)
        self.gray = (155, 158, 173)

        self.title_font = pygame.font.SysFont(
            "Segoe UI", 32, bold=True
        )

        self.subtitle_font = pygame.font.SysFont(
            "Segoe UI", 20, bold=True
        )

        self.normal_font = pygame.font.SysFont(
            "Segoe UI", 17
        )

        self.small_font = pygame.font.SysFont(
            "Segoe UI", 14
        )

    def reset(self):

        self.song_index = -1

    def text(
        self,
        screen,
        content,
        position,
        font=None,
        color=None
    ):

        font = font or self.normal_font
        color = color or self.white

        surface = font.render(
            str(content),
            True,
            color
        )

        screen.blit(surface, position)

    def button(
        self,
        screen,
        rect,
        label,
        action,
        clickable,
        pointer,
        active=False,
        enabled=True,
        primary=False
    ):

        if not enabled:

            color = self.panel

        elif primary:

            color = self.purple

        elif active:

            color = self.purple_dark

        elif rect.collidepoint(pointer):

            color = self.hover

        else:

            color = self.panel

        pygame.draw.rect(
            screen,
            color,
            rect,
            border_radius=10
        )

        if active and enabled:

            pygame.draw.rect(
                screen,
                self.purple,
                rect,
                width=2,
                border_radius=10
            )

        label = str(label)

        if self.normal_font.size(label)[0] > rect.width - 20:

            while (
                label
                and self.normal_font.size(
                    label + "..."
                )[0] > rect.width - 20
            ):

                label = label[:-1]

            label += "..."

        surface = self.normal_font.render(
            label,
            True,
            self.white if enabled else self.gray
        )

        screen.blit(
            surface,
            surface.get_rect(center=rect.center)
        )

        if enabled:

            clickable.append((rect, action))

    def handle_action(self, action, songs):

        kind, value = action

        config = self.manager.config

        if kind == "setup_mode":

            config.set_mode(value)

            if value == GameMode.FREE:

                self.song_index = -1

        elif kind == "setup_participants":

            config.participants = value

            if value == Participants.COOPERATIVE:

                config.instrument = Instrument.GUITAR

        elif kind == "setup_instrument":

            if config.participants == Participants.SOLO:

                config.instrument = value

        elif kind == "setup_song":

            if config.mode == GameMode.FREE:

                self.song_index = -1
                config.song_path = None

                return True

            if not songs:

                self.song_index = -1
                config.song_path = None

                return True

            self.song_index = (
                (self.song_index + 1 + value)
                % (len(songs) + 1)
            ) - 1

            if self.song_index == -1:

                config.song_path = None

            else:

                config.song_path = str(
                    songs[self.song_index]["path"]
                )

        elif kind == "setup_camera":

            config.camera_visible = (
                not config.camera_visible
            )

        elif kind == "setup_landmarks":

            config.landmarks_visible = (
                not config.landmarks_visible
            )

        else:

            return False

        return True

    def draw(
        self,
        screen,
        area,
        songs,
        clickable,
        pointer
    ):

        config = self.manager.config

        x = area.x + 25
        y = area.y + 15

        width = area.width - 50

        self.text(
            screen,
            "Configurar sessão",
            (x, y),
            self.title_font
        )

        self.button(
            screen,
            pygame.Rect(
                x + width - 100,
                y,
                100,
                38
            ),
            "Voltar",
            ("setup_back", None),
            clickable,
            pointer
        )

        y += 55

        self.text(
            screen,
            "Modo de execução",
            (x, y),
            self.subtitle_font
        )

        y += 30

        modes = [
            GameMode.FREE,
            GameMode.GUIDED,
            GameMode.ASSISTED
        ]

        mode_width = (width - 20) // 3

        for i, mode in enumerate(modes):

            self.button(
                screen,
                pygame.Rect(
                    x + i * (mode_width + 10),
                    y,
                    mode_width,
                    42
                ),
                mode.value,
                ("setup_mode", mode),
                clickable,
                pointer,
                active=config.mode == mode
            )

        y += 55

        self.text(
            screen,
            "Participantes",
            (x, y),
            self.subtitle_font
        )

        y += 30

        half = (width - 12) // 2

        for i, participant in enumerate(Participants):

            self.button(
                screen,
                pygame.Rect(
                    x + i * (half + 12),
                    y,
                    half,
                    42
                ),
                participant.value,
                ("setup_participants", participant),
                clickable,
                pointer,
                active=config.participants == participant
            )

        y += 55

        cooperative = (
            config.participants == Participants.COOPERATIVE
        )

        self.text(
            screen,
            "Distribuição dos instrumentos"
            if cooperative else "Instrumento",
            (x, y),
            self.subtitle_font
        )

        y += 30

        instruments = [
            Instrument.GUITAR,
            Instrument.PERCUSSION
        ]

        for i, instrument in enumerate(instruments):

            rect = pygame.Rect(
                x + i * (half + 12),
                y,
                half,
                65
            )

            if cooperative:

                pygame.draw.rect(
                    screen,
                    self.purple_dark,
                    rect,
                    border_radius=10
                )

                self.text(
                    screen,
                    f"Jogador {i + 1}",
                    (rect.x + 15, rect.y + 8),
                    self.small_font,
                    self.purple_light
                )

                self.text(
                    screen,
                    instrument.value,
                    (rect.x + 15, rect.y + 28),
                    self.subtitle_font
                )

            else:

                self.button(
                    screen,
                    rect,
                    instrument.value,
                    ("setup_instrument", instrument),
                    clickable,
                    pointer,
                    active=config.instrument == instrument
                )

        y += 78

        if config.mode != GameMode.FREE:

            self.text(
                screen,
                "Selecione uma música",
                (x, y),
                self.subtitle_font
            )

            y += 30

            if 0 <= self.song_index < len(songs):

                song_name = songs[self.song_index]["title"]

            elif not songs:

                song_name = "Nenhuma música disponível"

            else:

                song_name = "Nenhuma música selecionada"

            has_songs = bool(songs)

            self.button(
                screen,
                pygame.Rect(
                    x,
                    y,
                    45,
                    42
                ),
                "<",
                ("setup_song", -1),
                clickable,
                pointer,
                enabled=has_songs
            )

            self.button(
                screen,
                pygame.Rect(
                    x + 55,
                    y,
                    width - 110,
                    42
                ),
                song_name,
                ("setup_song", 1),
                clickable,
                pointer,
                enabled=has_songs,
                active=self.song_index >= 0
            )

            self.button(
                screen,
                pygame.Rect(
                    x + width - 45,
                    y,
                    45,
                    42
                ),
                ">",
                ("setup_song", 1),
                clickable,
                pointer,
                enabled=has_songs
            )

            y += 60

        self.text(
            screen,
            "Preferências",
            (x, y),
            self.subtitle_font
        )

        y += 30

        self.button(
            screen,
            pygame.Rect(
                x,
                y,
                half,
                38
            ),
            "Câmera: ligada"
            if config.camera_visible
            else "Câmera: desligada",
            ("setup_camera", None),
            clickable,
            pointer,
            active=config.camera_visible
        )

        self.button(
            screen,
            pygame.Rect(
                x + half + 12,
                y,
                half,
                38
            ),
            "Landmarks: ligados"
            if config.landmarks_visible
            else "Landmarks: desligados",
            ("setup_landmarks", None),
            clickable,
            pointer,
            active=config.landmarks_visible
        )

        y += 55

        valid = config.is_valid()

        self.button(
            screen,
            pygame.Rect(
                x,
                y,
                width,
                48
            ),
            "Iniciar sessão"
            if valid
            else "Selecione uma música",
            ("setup_start", None),
            clickable,
            pointer,
            enabled=valid,
            primary=True
        )
