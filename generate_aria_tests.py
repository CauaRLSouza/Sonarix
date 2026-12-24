import json
import numpy as np

from pathlib import Path
from scipy.io.wavfile import write


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "aria_tests"

SAMPLE_RATE = 22050
BPM = 120
BEAT_DURATION = 60 / BPM

NOTES = [
    "C", "C#", "D", "D#", "E", "F",
    "F#", "G", "G#", "A", "A#", "B"
]

RNG = np.random.default_rng(42)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def midi_to_frequency(midi):
    return 440.0 * 2 ** ((midi - 69) / 12)


def parse_chord(chord):
    if chord == "N":
        return None, []

    minor = chord.endswith("m")

    root = chord[:-1] if minor else chord

    intervals = [0, 3, 7] if minor else [0, 4, 7]

    return NOTES.index(root), intervals


def envelope(length, attack=0.015, release=0.08):
    result = np.ones(length)

    attack_samples = min(
        int(attack * SAMPLE_RATE),
        length // 2
    )

    release_samples = min(
        int(release * SAMPLE_RATE),
        length // 2
    )

    if attack_samples > 0:
        result[:attack_samples] = np.linspace(
            0, 1, attack_samples
        )

    if release_samples > 0:
        result[-release_samples:] = np.linspace(
            1, 0, release_samples
        )

    return result


def synth_note(
    midi,
    duration,
    instrument="guitar"
):
    length = round(duration * SAMPLE_RATE)

    t = np.arange(length) / SAMPLE_RATE

    frequency = midi_to_frequency(midi)

    signal = np.zeros(length)

    if instrument == "guitar":
        harmonics = [1.0, 0.45, 0.23, 0.12, 0.06]
        decay = 1.8

    elif instrument == "bass":
        harmonics = [1.0, 0.30, 0.10]
        decay = 0.8

    elif instrument == "melody":
        harmonics = [1.0, 0.25, 0.08]
        decay = 0.5

    else:
        harmonics = [1.0]
        decay = 0.0

    for index, amplitude in enumerate(harmonics):
        harmonic = index + 1

        if frequency * harmonic >= SAMPLE_RATE / 2:
            continue

        signal += (
            amplitude
            * np.sin(
                2 * np.pi
                * frequency
                * harmonic
                * t
            )
        )

    signal *= np.exp(-decay * t)

    signal *= envelope(length)

    peak = np.max(np.abs(signal)) if length else 0

    if peak > 0:
        signal /= peak

    return signal


def mix_at(destination, source, offset, volume=1.0):
    start = round(offset * SAMPLE_RATE)

    if start >= len(destination):
        return

    end = min(
        start + len(source),
        len(destination)
    )

    destination[start:end] += (
        source[:end - start] * volume
    )


def synth_chord(
    chord,
    duration,
    inversion=0,
    strummed=False
):
    length = round(duration * SAMPLE_RATE)

    result = np.zeros(length)

    root, intervals = parse_chord(chord)

    if root is None:
        return result

    pitches = [
        48 + root + interval
        for interval in intervals
    ]

    for _ in range(inversion):
        pitches.append(pitches.pop(0) + 12)

    pitches.append(pitches[0] + 12)

    for index, pitch in enumerate(pitches):
        offset = index * 0.018 if strummed else 0.0

        note_duration = duration - offset

        if note_duration <= 0:
            continue

        note = synth_note(
            pitch,
            note_duration,
            "guitar"
        )

        mix_at(
            result,
            note,
            offset,
            0.25
        )

    return result


def synth_bass(
    chord,
    duration,
    inversion=0
):
    length = round(duration * SAMPLE_RATE)

    result = np.zeros(length)

    root, intervals = parse_chord(chord)

    if root is None:
        return result

    pitch = 36 + root + intervals[inversion]

    beat_count = int(
        np.ceil(duration / BEAT_DURATION)
    )

    for beat in range(beat_count):
        offset = beat * BEAT_DURATION

        note_duration = min(
            BEAT_DURATION * 0.85,
            duration - offset
        )

        if note_duration <= 0:
            continue

        note = synth_note(
            pitch,
            note_duration,
            "bass"
        )

        mix_at(
            result,
            note,
            offset,
            0.65
        )

    return result


def synth_melody(
    chord,
    duration
):
    length = round(duration * SAMPLE_RATE)

    result = np.zeros(length)

    root, intervals = parse_chord(chord)

    if root is None:
        return result

    available = [
        72 + root + interval
        for interval in intervals
    ]

    available.extend([
        72 + root + 2,
        72 + root + 9
    ])

    step_duration = BEAT_DURATION / 2

    steps = int(
        np.ceil(duration / step_duration)
    )

    for step in range(steps):
        offset = step * step_duration

        note_duration = min(
            step_duration * 0.90,
            duration - offset
        )

        if note_duration <= 0:
            continue

        pitch = int(RNG.choice(available))

        note = synth_note(
            pitch,
            note_duration,
            "melody"
        )

        mix_at(
            result,
            note,
            offset,
            0.40
        )

    return result


def synth_kick():
    duration = 0.18

    t = np.arange(
        round(duration * SAMPLE_RATE)
    ) / SAMPLE_RATE

    phase = 2 * np.pi * (
        45 * t
        + 90 * (1 - np.exp(-35 * t)) / 35
    )

    return (
        np.sin(phase)
        * np.exp(-24 * t)
    )


def synth_snare():
    duration = 0.14

    t = np.arange(
        round(duration * SAMPLE_RATE)
    ) / SAMPLE_RATE

    noise = RNG.uniform(
        -1, 1, len(t)
    )

    return (
        noise * 0.75
        + np.sin(2 * np.pi * 180 * t) * 0.25
    ) * np.exp(-35 * t)


def synth_hihat():
    duration = 0.055

    t = np.arange(
        round(duration * SAMPLE_RATE)
    ) / SAMPLE_RATE

    noise = RNG.uniform(
        -1, 1, len(t)
    )

    noise = np.diff(
        noise,
        prepend=noise[0]
    )

    return noise * np.exp(-75 * t)


def synth_rhythm(duration):
    length = round(duration * SAMPLE_RATE)

    result = np.zeros(length)

    kick = synth_kick()
    snare = synth_snare()
    hihat = synth_hihat()

    beat_count = int(
        np.ceil(duration / BEAT_DURATION)
    )

    for beat in range(beat_count):
        offset = beat * BEAT_DURATION

        if beat % 2 == 0:
            mix_at(
                result,
                kick,
                offset,
                0.45
            )

        else:
            mix_at(
                result,
                snare,
                offset,
                0.30
            )

        mix_at(
            result,
            hihat,
            offset,
            0.12
        )

        mix_at(
            result,
            hihat,
            offset + BEAT_DURATION / 2,
            0.08
        )

    return result


def generate_test(
    name,
    progression,
    bass=False,
    melody=False,
    rhythm=False,
    inversions=False,
    strummed=False
):
    total_duration = sum(
        beats * BEAT_DURATION
        for _, beats in progression
    )

    audio = np.zeros(
        round(total_duration * SAMPLE_RATE)
    )

    reference = []

    current_time = 0.0

    for index, (chord, beats) in enumerate(
        progression
    ):
        duration = beats * BEAT_DURATION

        inversion = index % 3 if inversions else 0

        if chord != "N":
            if strummed:
                for beat in range(beats):
                    offset = beat * BEAT_DURATION

                    chord_audio = synth_chord(
                        chord,
                        min(
                            BEAT_DURATION * 1.4,
                            duration - offset
                        ),
                        inversion,
                        True
                    )

                    mix_at(
                        audio,
                        chord_audio,
                        current_time + offset,
                        0.65
                    )

            else:
                chord_audio = synth_chord(
                    chord,
                    duration,
                    inversion
                )

                mix_at(
                    audio,
                    chord_audio,
                    current_time,
                    0.65
                )

            if bass:
                mix_at(
                    audio,
                    synth_bass(
                        chord,
                        duration,
                        inversion
                    ),
                    current_time,
                    0.55
                )

            if melody:
                mix_at(
                    audio,
                    synth_melody(
                        chord,
                        duration
                    ),
                    current_time,
                    0.55
                )

            if rhythm:
                mix_at(
                    audio,
                    synth_rhythm(duration),
                    current_time,
                    0.65
                )

        reference.append({
            "start": round(current_time, 4),
            "end": round(
                current_time + duration,
                4
            ),
            "chord": chord
        })

        current_time += duration

    peak = np.max(np.abs(audio))

    if peak > 0:
        audio = audio / peak * 0.90

    pcm = (
        np.clip(audio, -1, 1)
        * 32767
    ).astype(np.int16)

    audio_path = OUTPUT_DIR / f"{name}.wav"

    write(
        str(audio_path),
        SAMPLE_RATE,
        pcm
    )

    data = {
        "name": name,
        "audio": audio_path.name,
        "sample_rate": SAMPLE_RATE,
        "duration": total_duration,
        "bpm": BPM,
        "time_signature": "4/4",
        "beats": [
            round(float(t), 4)
            for t in np.arange(
                0,
                total_duration,
                BEAT_DURATION
            )
        ],
        "chords": reference,
        "configuration": {
            "bass": bass,
            "melody": melody,
            "rhythm": rhythm,
            "inversions": inversions,
            "strummed": strummed
        }
    }

    reference_path = (
        OUTPUT_DIR / f"{name}.json"
    )

    with reference_path.open(
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            data,
            file,
            indent=4
        )

    print(
        f"{name:<30}"
        f"{total_duration:>7.2f}s"
        f"  {len(reference)} segmentos"
    )


def main():
    print("=" * 70)
    print("ARIA BENCHMARK - TEST GENERATOR")
    print("=" * 70)

    isolated = []

    for note in NOTES:
        isolated.extend([
            (note, 4),
            ("N", 2),
            (note + "m", 4),
            ("N", 2)
        ])

    progression = [
        ("C", 4),
        ("G", 4),
        ("Am", 4),
        ("F", 4),
        ("Dm", 4),
        ("Em", 4),
        ("F", 4),
        ("G", 4),
        ("C", 8)
    ]

    progression_two = [
        ("D", 4),
        ("A", 4),
        ("Bm", 4),
        ("G", 4),
        ("Em", 4),
        ("F#m", 4),
        ("G", 4),
        ("A", 4),
        ("D", 8)
    ]

    silence = [
        ("N", 4),
        ("C", 4),
        ("N", 2),
        ("Am", 4),
        ("N", 4),
        ("F", 4),
        ("G", 4),
        ("N", 8),
        ("C", 4),
        ("N", 2)
    ]

    generate_test(
        "01_isolated_chords",
        isolated
    )

    generate_test(
        "02_basic_progression",
        progression
    )

    generate_test(
        "03_bass_progression",
        progression,
        bass=True,
        strummed=True
    )

    generate_test(
        "04_chord_inversions",
        progression_two,
        bass=True,
        inversions=True,
        strummed=True
    )

    generate_test(
        "05_melodic_interference",
        progression,
        bass=True,
        melody=True,
        strummed=True
    )

    generate_test(
        "06_full_arrangement",
        progression + progression_two,
        bass=True,
        melody=True,
        rhythm=True,
        strummed=True
    )

    generate_test(
        "07_silence_detection",
        silence,
        bass=True
    )

    print("=" * 70)
    print(f"Arquivos salvos em: {OUTPUT_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()