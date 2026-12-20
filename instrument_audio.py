import pygame

from pathlib import Path


class InstrumentAudio:

    def __init__(self, base_dir):
        self.base_dir = Path(base_dir)
        self.sounds = {}
        self.volume = 0.8

        if not pygame.mixer.get_init():
            pygame.mixer.init(
                frequency=44100,
                size=-16,
                channels=2,
                buffer=256
            )

        pygame.mixer.set_num_channels(32)

        self.load_percussion()

    def load_percussion(self):
        directory = self.base_dir / "sounds" / "percussion"

        for name in ("kick", "snare", "hihat", "crash"):
            path = directory / f"{name}.wav"

            if not path.exists():
                print(f"Som nao encontrado: {path}")
                continue

            self.sounds[name] = pygame.mixer.Sound(str(path))

    def play(self, name, intensity=1.0):
        sound = self.sounds.get(name)

        if sound is None:
            return False

        intensity = max(0.0, min(1.0, float(intensity)))

        channel = pygame.mixer.find_channel()

        if channel is None:
            return False

        channel.set_volume(self.volume * intensity)
        channel.play(sound)

        return True

    def set_volume(self, volume):
        self.volume = max(0.0, min(1.0, float(volume)))