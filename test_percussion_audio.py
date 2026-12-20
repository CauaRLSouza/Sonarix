import pygame

from pathlib import Path
from instrument_audio import InstrumentAudio


pygame.mixer.pre_init(44100, -16, 2, 256)
pygame.init()

screen = pygame.display.set_mode((600, 300))
pygame.display.set_caption("Sonarix - Percussion Audio Test")

audio = InstrumentAudio(Path(__file__).resolve().parent)

font = pygame.font.SysFont("Segoe UI", 24)
clock = pygame.time.Clock()

pads = [
    ("1", "kick", "BUMBO", (190, 55, 55)),
    ("2", "snare", "CAIXA", (55, 110, 210)),
    ("3", "hihat", "CHIMBAL", (200, 165, 40)),
    ("4", "crash", "PRATO", (145, 75, 210))
]

active = {}
running = True

while running:
    now = pygame.time.get_ticks()

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                running = False

            for key, name, label, color in pads:
                if event.unicode == key:
                    audio.play(name)
                    active[name] = now + 150

    screen.fill((16, 18, 24))

    for i, (key, name, label, color) in enumerate(pads):
        rect = pygame.Rect(
            20 + (i % 2) * 290,
            20 + (i // 2) * 140,
            270,
            120
        )

        current_color = (
            tuple(min(255, c + 65) for c in color)
            if active.get(name, 0) > now
            else color
        )

        pygame.draw.rect(
            screen,
            current_color,
            rect,
            border_radius=14
        )

        text = font.render(
            f"{key} - {label}",
            True,
            (255, 255, 255)
        )

        screen.blit(
            text,
            text.get_rect(center=rect.center)
        )

    pygame.display.flip()
    clock.tick(60)

pygame.quit()