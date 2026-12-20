
from dataclasses import dataclass
from enum import Enum


class GameMode(Enum):

    FREE = "Livre"
    GUIDED = "Guiado"
    ASSISTED = "Assistido"


class Instrument(Enum):

    GUITAR = "Violão"
    PERCUSSION = "Percussão"


class Participants(Enum):

    SOLO = "Solo"
    COOPERATIVE = "Cooperativo"


class SessionState(Enum):

    MENU = "Menu"
    SETUP = "Configuração"
    PLAYING = "Executando"
    PAUSED = "Pausado"


@dataclass
class SessionConfig:

    mode: GameMode = GameMode.FREE

    participants: Participants = Participants.SOLO

    instrument: Instrument = Instrument.GUITAR

    song_path: str | None = None

    camera_visible: bool = True

    landmarks_visible: bool = True

    instrument_overlay: bool = False

    def set_mode(self, mode):

        self.mode = mode

        if mode == GameMode.FREE:
            self.song_path = None

    def get_instruments(self):

        if self.participants == Participants.COOPERATIVE:

            return [
                Instrument.GUITAR,
                Instrument.PERCUSSION
            ]

        return [self.instrument]

    def get_player_instrument(self, player):

        instruments = self.get_instruments()

        if 1 <= player <= len(instruments):

            return instruments[player - 1]

        return None

    def is_valid(self):

        if self.mode == GameMode.FREE:

            return self.song_path is None

        return bool(self.song_path)


class SessionManager:

    def __init__(self):

        self.config = SessionConfig()

        self.state = SessionState.MENU

    def open_setup(self, mode=GameMode.FREE):

        if self.state in (
            SessionState.PLAYING,
            SessionState.PAUSED
        ):

            return False

        self.config = SessionConfig(mode=mode)

        self.state = SessionState.SETUP

        return True

    def start(self):

        if self.state != SessionState.SETUP:

            return False

        if not self.config.is_valid():

            return False

        self.state = SessionState.PLAYING

        return True

    def pause(self):

        if self.state != SessionState.PLAYING:

            return False

        self.state = SessionState.PAUSED

        return True

    def resume(self):

        if self.state != SessionState.PAUSED:

            return False

        self.state = SessionState.PLAYING

        return True

    def toggle_pause(self):

        if self.state == SessionState.PLAYING:

            return self.pause()

        if self.state == SessionState.PAUSED:

            return self.resume()

        return False

    def back(self):

        if self.state == SessionState.PLAYING:

            return False

        if self.state == SessionState.PAUSED:

            self.state = SessionState.SETUP

            return True

        if self.state == SessionState.SETUP:

            self.state = SessionState.MENU

            return True

        return False

    def finish(self):

        self.state = SessionState.MENU

    @property
    def navigation_enabled(self):

        return self.state != SessionState.PLAYING

    @property
    def instruments_enabled(self):

        return self.state == SessionState.PLAYING

    @property
    def is_playing(self):

        return self.state == SessionState.PLAYING

    @property
    def is_paused(self):

        return self.state == SessionState.PAUSED
