import sys
import time

from pathlib import Path
from tkinter import Tk, filedialog
from aria import ARIA


BASE_DIR = Path(__file__).resolve().parent


def select_audio():
    root = Tk()
    root.withdraw()
    root.attributes("-topmost", True)

    songs_dir = BASE_DIR / "songs"

    path = filedialog.askopenfilename(
        title="ARIA - Selecionar musica",
        initialdir=str(
            songs_dir
            if songs_dir.exists()
            else BASE_DIR
        ),
        filetypes=[
            (
                "Arquivos de audio",
                "*.mp3 *.wav *.flac *.ogg *.m4a"
            ),
            ("Todos os arquivos", "*.*")
        ]
    )

    root.destroy()

    return path


def format_time(seconds):
    milliseconds = round(seconds * 1000)

    minutes, remainder = divmod(
        milliseconds,
        60000
    )

    seconds, milliseconds = divmod(
        remainder,
        1000
    )

    return (
        f"{minutes:02d}:"
        f"{seconds:02d}."
        f"{milliseconds:03d}"
    )


def progress(message):
    print(f"  {message}", flush=True)


def separator():
    print("=" * 72)


def main():
    separator()
    print("ARIA V1.0")
    print("Audio Recognition and Intelligent Analysis")
    separator()

    audio_path = (
        sys.argv[1]
        if len(sys.argv) > 1
        else select_audio()
    )

    if not audio_path:
        print("Nenhuma musica selecionada.")
        return

    print(f"\nArquivo: {Path(audio_path).name}")
    print()

    analyzer = ARIA(BASE_DIR)

    start = time.perf_counter()

    try:
        result, output_path = analyzer.analyze(
            audio_path,
            progress=progress
        )

    except Exception as error:
        print(f"\nErro: {error}")
        raise

    elapsed = time.perf_counter() - start

    compatibility = result["compatibility"]

    print()
    separator()
    print("RESULTADOS")
    separator()

    print(
        f"Duracao: "
        f"{format_time(result['duration'])}"
    )

    print(
        f"BPM estimado: "
        f"{result['bpm']}"
    )

    print(
        f"Tonalidade estimada: "
        f"{result['key']['name']}"
    )

    print(
        f"Similaridade tonal: "
        f"{result['key']['score']:.3f}"
    )

    print(
        f"Batidas detectadas: "
        f"{len(result['beats'])}"
    )

    print(
        f"Segmentos harmonicos: "
        f"{len(result['chords'])}"
    )

    print(
        f"Tempo de processamento: "
        f"{elapsed:.2f}s"
    )

    print()
    separator()
    print("ESTATISTICAS HARMONICAS")
    separator()

    print(
        f"{'ACORDE':<12}"
        f"{'OCORRENCIAS':<15}"
        f"{'DURACAO':<15}"
        f"{'PERCENTUAL'}"
    )

    print("-" * 72)

    for item in result["statistics"]:
        print(
            f"{item['chord']:<12}"
            f"{item['occurrences']:<15}"
            f"{item['duration']:<15.2f}"
            f"{item['percentage']:.2f}%"
        )

    print()
    separator()
    print("COMPATIBILIDADE COM SONARIX")
    separator()

    print(
        f"Compatibilidade estimada: "
        f"{compatibility['percentage']:.2f}%"
    )

    print(
        f"Cobertura harmonica estimada: "
        f"{compatibility['coverage']:.2f}%"
    )

    print(
        "Acordes suportados: "
        + (
            ", ".join(
                compatibility["supported_chords"]
            )
            or "Nenhum"
        )
    )

    print(
        "Acordes nao suportados: "
        + (
            ", ".join(
                compatibility["unsupported_chords"]
            )
            or "Nenhum"
        )
    )

    print(
        f"Tempo sem acorde definido: "
        f"{compatibility['unknown_duration']:.2f}s"
    )

    print()
    separator()
    print("PROGRESSAO HARMONICA")
    separator()

    print(
        f"{'INICIO':<14}"
        f"{'FIM':<14}"
        f"{'ACORDE':<12}"
        f"{'SCORE':<12}"
        f"{'SUPORTE'}"
    )

    print("-" * 72)

    for segment in result["chords"]:
        supported = (
            "-"
            if segment["chord"] == "N"
            else "SIM"
            if segment["supported"]
            else "NAO"
        )

        print(
            f"{format_time(segment['start']):<14}"
            f"{format_time(segment['end']):<14}"
            f"{segment['chord']:<12}"
            f"{segment['score']:<12.3f}"
            f"{supported}"
        )

    print()
    separator()
    print("ANALISE CONCLUIDA")
    print(f"JSON salvo em:\n{output_path}")
    separator()


if __name__ == "__main__":
    main()