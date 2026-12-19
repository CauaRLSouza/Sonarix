
from pathlib import Path
from mutagen.mp3 import MP3

BASE_DIR = Path(__file__).resolve().parent
SONGS_DIR = BASE_DIR / "songs"


def load_songs():

    songs = []

    for path in sorted(SONGS_DIR.glob("*.mp3")):

        try:
            audio = MP3(path)

            title = path.stem
            artist = "Desconhecido"

            # Extrair informações do nome do arquivo
            if " - " in path.stem:
                title, artist = path.stem.split(" - ", 1)

            # Priorizar metadados, quando disponíveis
            if audio.tags:

                if "TIT2" in audio.tags:
                    title = str(audio.tags["TIT2"])

                if "TPE1" in audio.tags:
                    artist = str(audio.tags["TPE1"])

            songs.append({
                "title": title,
                "artist": artist,
                "path": str(path),
                "duration": audio.info.length
            })

        except Exception as error:
            print(f"Erro ao carregar {path.name}: {error}")

    return songs


def format_duration(seconds):

    seconds = int(seconds)

    minutes = seconds // 60
    remaining = seconds % 60

    return f"{minutes:02d}:{remaining:02d}"


if __name__ == "__main__":

    songs = load_songs()

    print("\n=== SERTANEURAL ===")
    print("Biblioteca musical\n")

    for index, song in enumerate(songs, start=1):

        duration = format_duration(song["duration"])

        print(f"{index}. {song['title']}")
        print(f"   Artista: {song['artist']}")
        print(f"   Duracao: {duration}\n")

    print(f"Total: {len(songs)} musicas")
