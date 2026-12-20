
from audio_player import AudioPlayer
from music_library import load_songs, format_duration


songs = load_songs()

if not songs:
    print("Nenhuma musica encontrada.")
    raise SystemExit


player = AudioPlayer()

try:

    print("\n=== SONARIX ===")
    print("Biblioteca musical\n")

    for index, song in enumerate(songs, start=1):

        duration = format_duration(song["duration"])

        print(
            f"{index}. {song['title']} "
            f"- {song['artist']} ({duration})"
        )

    choice = int(input("\nSelecione uma musica: ")) - 1

    if not 0 <= choice < len(songs):
        print("Opcao invalida.")
        raise SystemExit

    song = songs[choice]

    player.play(song["path"])

    print(f"\nReproduzindo: {song['title']}")

    print("\nP - Pausar ou retomar")
    print("S - Parar")
    print("+ - Aumentar volume")
    print("- - Diminuir volume")
    print("T - Mostrar tempo")
    print("Q - Sair")

    while True:

        command = input("\nComando: ").lower().strip()

        if command == "p":

            player.toggle_pause()

            if player.paused:
                print("Musica pausada.")

            elif player.is_playing():
                print("Musica retomada.")

            else:
                print("Nenhuma musica em reproducao.")

        elif command == "s":

            player.stop()
            print("Musica interrompida.")

        elif command == "+":

            player.set_volume(player.volume + 0.1)
            print(f"Volume: {player.volume:.0%}")

        elif command == "-":

            player.set_volume(player.volume - 0.1)
            print(f"Volume: {player.volume:.0%}")

        elif command == "t":

            position = format_duration(
                player.get_position()
            )

            duration = format_duration(
                song["duration"]
            )

            print(f"{position} / {duration}")

        elif command == "q":

            break

finally:

    player.close()
