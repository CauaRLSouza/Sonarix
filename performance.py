
import pygame

from session import Participants


class PerformanceScreen:

    def __init__(self, manager):

        self.manager = manager

        self.bg = (16, 18, 24)
        self.panel = (29, 32, 42)
        self.purple = (139, 92, 246)
        self.purple_light = (196, 181, 253)
        self.white = (242, 242, 247)
        self.gray = (155, 158, 173)
        self.green = (34, 197, 94)

        self.title_font = pygame.font.SysFont(
            "Segoe UI", 30, bold=True
        )

        self.normal_font = pygame.font.SysFont(
            "Segoe UI", 18
        )

        self.small_font = pygame.font.SysFont(
            "Segoe UI", 14
        )

    def text(
        self,
        screen,
        value,
        position,
        font=None,
        color=None
    ):

        surface = (font or self.normal_font).render(
            str(value),
            True,
            color or self.white
        )

        screen.blit(surface, position)

    def button(
        self,
        screen,
        rect,
        label,
        action,
        clickable,
        pointer
    ):

        color = (
            self.purple
            if rect.collidepoint(pointer)
            else self.panel
        )

        pygame.draw.rect(
            screen,
            color,
            rect,
            border_radius=10
        )

        surface = self.normal_font.render(
            label,
            True,
            self.white
        )

        screen.blit(
            surface,
            surface.get_rect(center=rect.center)
        )

        clickable.append((rect, action))

    def draw(
        self,
        screen,
        camera_surface,
        clickable,
        pointer
    ):

        width, height = screen.get_size()

        config = self.manager.config

        screen.fill(self.bg)

        self.text(
            screen,
            f"Sonarix | Modo {config.mode.value}",
            (30, 20),
            self.title_font
        )

        self.text(
            screen,
            config.participants.value,
            (32, 63),
            self.small_font,
            self.gray
        )

        camera_area = pygame.Rect(
            30,
            105,
            width - 60,
            height - 235
        )

        pygame.draw.rect(
            screen,
            self.panel,
            camera_area,
            border_radius=12
        )

        if (
            config.camera_visible
            and camera_surface is not None
        ):

            source_width, source_height = (
                camera_surface.get_size()
            )

            scale = min(
                camera_area.width / source_width,
                camera_area.height / source_height
            )

            preview = pygame.transform.smoothscale(
                camera_surface,
                (
                    int(source_width * scale),
                    int(source_height * scale)
                )
            )

            screen.blit(
                preview,
                preview.get_rect(
                    center=camera_area.center
                )
            )

        else:

            label = (
                "Câmera indisponível"
                if config.camera_visible
                else "Prévia da câmera desativada"
            )

            surface = self.normal_font.render(
                label,
                True,
                self.gray
            )

            screen.blit(
                surface,
                surface.get_rect(
                    center=camera_area.center
                )
            )

        instruments = config.get_instruments()

        gap = 15

        card_width = (
            width - 60
            - gap * (len(instruments) - 1)
        ) // len(instruments)

        for i, instrument in enumerate(instruments):

            rect = pygame.Rect(
                30 + i * (card_width + gap),
                height - 115,
                card_width,
                62
            )

            pygame.draw.rect(
                screen,
                self.panel,
                rect,
                border_radius=10
            )

            player_name = (
                f"Jogador {i + 1}"
                if config.participants
                == Participants.COOPERATIVE
                else "Jogador"
            )

            self.text(
                screen,
                f"{player_name} — {instrument.value}",
                (rect.x + 15, rect.y + 8),
                self.normal_font,
                self.purple_light
            )

            self.text(
                screen,
                "Instrumento ainda não integrado",
                (rect.x + 15, rect.y + 35),
                self.small_font,
                self.gray
            )

        if self.manager.is_playing:

            self.text(
                screen,
                "ESPAÇO ou Palma + Punho: Pausar",
                (30, height - 34),
                self.small_font,
                self.gray
            )

            label = "Somente Play/Pause ativo"

            surface = self.small_font.render(
                label,
                True,
                self.gray
            )

            screen.blit(
                surface,
                (
                    width - surface.get_width() - 30,
                    height - 34
                )
            )

        elif self.manager.is_paused:

            overlay = pygame.Surface(
                (width, height),
                pygame.SRCALPHA
            )

            overlay.fill((0, 0, 0, 175))

            screen.blit(overlay, (0, 0))

            menu = pygame.Rect(
                width // 2 - 200,
                height // 2 - 160,
                400,
                320
            )

            pygame.draw.rect(
                screen,
                self.bg,
                menu,
                border_radius=18
            )

            title = self.title_font.render(
                "Sessão pausada",
                True,
                self.white
            )

            screen.blit(
                title,
                title.get_rect(
                    center=(
                        menu.centerx,
                        menu.y + 48
                    )
                )
            )

            buttons = [
                (
                    "Retomar sessão",
                    "session_resume"
                ),
                (
                    "Voltar à configuração",
                    "setup_back"
                ),
                (
                    "Encerrar sessão",
                    "session_finish"
                )
            ]

            for i, (label, action) in enumerate(buttons):

                self.button(
                    screen,
                    pygame.Rect(
                        menu.x + 30,
                        menu.y + 90 + i * 60,
                        340,
                        48
                    ),
                    label,
                    (action, None),
                    clickable,
                    pointer
                )

            self.text(
                screen,
                "ESPAÇO: Retomar | V / ESC: Voltar",
                (menu.x + 30, menu.bottom - 35),
                self.small_font,
                self.gray
            )
