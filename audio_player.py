
import pygame


class AudioPlayer:

    def __init__(self):

        pygame.mixer.init()

        self.current_song = None
        self.paused = False
        self.volume = 0.7

        pygame.mixer.music.set_volume(self.volume)

    def play(self, song_path):

        pygame.mixer.music.load(song_path)
        pygame.mixer.music.play()

        self.current_song = song_path
        self.paused = False

    def pause(self):

        if self.is_playing():

            pygame.mixer.music.pause()
            self.paused = True

    def resume(self):

        if self.paused:

            pygame.mixer.music.unpause()
            self.paused = False

    def toggle_pause(self):

        if self.paused:
            self.resume()

        elif self.is_playing():
            self.pause()

    def stop(self):

        pygame.mixer.music.stop()

        self.current_song = None
        self.paused = False

    def set_volume(self, volume):

        self.volume = max(0.0, min(1.0, volume))

        pygame.mixer.music.set_volume(self.volume)

    def is_playing(self):

        return pygame.mixer.music.get_busy() and not self.paused

    def get_position(self):

        position = pygame.mixer.music.get_pos()

        return max(0, position / 1000)

    def close(self):

        self.stop()
        pygame.mixer.quit()
