
import pygame

from pathlib import Path
from session import Participants, GameMode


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
        self.green_dark = (20, 55, 40)

        self.title_font = pygame.font.SysFont("Segoe UI", 30, bold=True)
        self.normal_font = pygame.font.SysFont("Segoe UI", 18)
        self.small_font = pygame.font.SysFont("Segoe UI", 14)
        self.bold_font = pygame.font.SysFont("Segoe UI", 18, bold=True)

    def text(self, screen, value, position, font=None, color=None):
        surface = (font or self.normal_font).render(
            str(value), True, color or self.white
        )
        screen.blit(surface, position)

    def centered(self, screen, value, position, font=None, color=None):
        surface = (font or self.normal_font).render(
            str(value), True, color or self.white
        )
        screen.blit(surface, surface.get_rect(center=position))

    def fitted(self, screen, value, position, max_width, font=None, color=None):
        font = font or self.normal_font
        value = str(value)

        if font.size(value)[0] > max_width:
            while value and font.size(value + "...")[0] > max_width:
                value = value[:-1]
            value += "..."

        self.text(screen, value, position, font, color)

    def button(self, screen, rect, label, action, clickable, pointer, active=False):
        color = (
            self.purple if rect.collidepoint(pointer)
            else self.green_dark if active
            else self.panel
        )

        pygame.draw.rect(screen, color, rect, border_radius=10)

        self.centered(
            screen, label, rect.center,
            self.bold_font if active else self.normal_font,
            self.green if active else self.white
        )

        clickable.append((rect, action))

    def draw_camera(self, screen, camera_surface, area):
        config = self.manager.config

        pygame.draw.rect(screen, self.panel, area, border_radius=12)

        if config.camera_visible and camera_surface is not None:
            source_width, source_height = camera_surface.get_size()

            scale = min(
                area.width / source_width,
                area.height / source_height
            )

            preview = pygame.transform.smoothscale(
                camera_surface,
                (int(source_width * scale), int(source_height * scale))
            )

            screen.blit(preview, preview.get_rect(center=area.center))

        else:
            label = (
                "Câmera indisponível"
                if config.camera_visible
                else "Prévia da câmera desativada"
            )

            self.centered(screen, label, area.center, color=self.gray)

    def draw_instruments(self, screen, width, height):
        config = self.manager.config
        instruments = config.get_instruments()

        gap = 15
        card_width = (width - 60 - gap * (len(instruments) - 1)) // len(instruments)

        for i, instrument in enumerate(instruments):
            rect = pygame.Rect(
                30 + i * (card_width + gap),
                height - 115,
                card_width,
                62
            )

            pygame.draw.rect(screen, self.panel, rect, border_radius=10)

            player_name = (
                f"Jogador {i + 1}"
                if config.participants == Participants.COOPERATIVE
                else "Jogador"
            )

            self.text(
                screen,
                f"{player_name} — {instrument.value}",
                (rect.x + 15, rect.y + 8),
                color=self.purple_light
            )

            self.text(
                screen,
                "Instrumento ainda não integrado",
                (rect.x + 15, rect.y + 35),
                self.small_font,
                self.gray
            )

    def draw_pause(self, screen, clickable, pointer):
        width, height = screen.get_size()
        config = self.manager.config
        musical_mode = config.mode != GameMode.FREE

        overlay = pygame.Surface((width, height), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 175))
        screen.blit(overlay, (0, 0))

        menu_width = 520
        menu_height = 590 if musical_mode else 420

        menu = pygame.Rect(
            (width - menu_width) // 2,
            (height - menu_height) // 2,
            menu_width,
            menu_height
        )

        pygame.draw.rect(screen, self.bg, menu, border_radius=18)

        self.centered(
            screen,
            "Sessão pausada",
            (menu.centerx, menu.y + 38),
            self.title_font
        )

        self.centered(
            screen,
            f"Modo {config.mode.value} | {config.participants.value}",
            (menu.centerx, menu.y + 72),
            self.small_font,
            self.gray
        )

        x = menu.x + 25
        content_width = menu.width - 50
        y = menu.y + 100

        if musical_mode:
            song_panel = pygame.Rect(x, y, content_width, 150)

            pygame.draw.rect(
                screen, self.panel, song_panel, border_radius=10
            )

            self.text(
                screen,
                "MÚSICA SELECIONADA",
                (x + 15, y + 10),
                self.small_font,
                self.gray
            )

            song_name = (
                Path(config.song_path).stem
                if config.song_path
                else "Nenhuma música selecionada"
            )

            self.fitted(
                screen, song_name,
                (x + 15, y + 34),
                content_width - 30,
                self.bold_font,
                self.purple_light
            )

            controls = [
                ("←  -1", -1),
                ("↓  -2", -2),
                ("↑  +2", 2),
                ("→  +1", 1)
            ]

            gap = 8
            control_width = (content_width - 30 - gap * 3) // 4

            for i, (label, offset) in enumerate(controls):
                rect = pygame.Rect(
                    x + 15 + i * (control_width + gap),
                    y + 70,
                    control_width,
                    40
                )

                self.button(
                    screen, rect, label,
                    ("session_song", offset),
                    clickable, pointer
                )

            self.centered(
                screen,
                "Use os flicks ou as setas para trocar de música",
                (menu.centerx, y + 130),
                self.small_font,
                self.gray
            )

            y += 170

        enabled = config.instrument_overlay

        status = "ATIVADO" if enabled else "DESATIVADO"
        status_color = self.green if enabled else self.gray

        visual_panel = pygame.Rect(x, y, content_width, 100)

        pygame.draw.rect(
            screen,
            self.green_dark if enabled else self.panel,
            visual_panel,
            border_radius=10
        )

        pygame.draw.circle(
            screen, status_color,
            (x + 20, y + 25), 5
        )

        self.text(
            screen,
            "Instrumento visual",
            (x + 35, y + 14),
            self.bold_font
        )

        self.text(
            screen,
            status,
            (x + 35, y + 43),
            self.bold_font,
            status_color
        )

        self.text(
            screen,
            "Gesto OK ou tecla O",
            (x + 15, y + 77),
            self.small_font,
            self.gray
        )

        self.button(
            screen,
            pygame.Rect(visual_panel.right - 140, y + 25, 125, 45),
            "Desativar" if enabled else "Ativar",
            ("toggle_overlay", None),
            clickable,
            pointer,
            enabled
        )

        y += 120

        buttons = [
            ("Retomar sessão", "session_resume"),
            ("Voltar à configuração", "setup_back"),
            ("Encerrar sessão", "session_finish")
        ]

        for i, (label, action) in enumerate(buttons):
            self.button(
                screen,
                pygame.Rect(x, y + i * 50, content_width, 42),
                label,
                (action, None),
                clickable,
                pointer
            )

        self.centered(
            screen,
            "ESPAÇO: Retomar | V / ESC: Voltar",
            (menu.centerx, menu.bottom - 20),
            self.small_font,
            self.gray
        )

    def draw(self, screen, camera_surface, clickable, pointer):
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

        camera_area = pygame.Rect(30, 105, width - 60, height - 235)

        self.draw_camera(screen, camera_surface, camera_area)
        self.draw_instruments(screen, width, height)

        if self.manager.is_playing:
            self.text(
                screen,
                "ESPAÇO ou Palma + Punho: Pausar",
                (30, height - 34),
                self.small_font,
                self.gray
            )

            label = "Somente Play/Pause ativo"
            surface = self.small_font.render(label, True, self.gray)

            screen.blit(
                surface,
                (width - surface.get_width() - 30, height - 34)
            )

        elif self.manager.is_paused:
            self.draw_pause(screen, clickable, pointer)
