
import json
import hashlib
import re
import math
import soundfile as sf

from pathlib import Path
from collections import Counter, defaultdict


BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "aria_datasets" / "guitarset"
ANNOTATION_DIR = DATASET_DIR / "annotation"
AUDIO_DIR = DATASET_DIR / "audio_mono-mic"
REFERENCE_DIR = DATASET_DIR / "references_v1_1"

NOTES = [
    "C", "C#", "D", "D#", "E", "F",
    "F#", "G", "G#", "A", "A#", "B"
]

NOTE_VALUES = {
    "C": 0,
    "D": 2,
    "E": 4,
    "F": 5,
    "G": 7,
    "A": 9,
    "B": 11
}

MAJOR_QUALITIES = {
    "maj", "maj6", "maj7", "maj9",
    "maj11", "maj13", "6", "7",
    "9", "11", "13"
}

MINOR_QUALITIES = {
    "min", "min6", "min7", "min9",
    "min11", "min13", "minmaj7"
}

STYLES = {
    "BN": "Bossa Nova",
    "Funk": "Funk",
    "Jazz": "Jazz",
    "Rock": "Rock",
    "SS": "Singer-Songwriter"
}

EPSILON = 0.00001


def separator():
    print("=" * 76)


def hash_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(65536), b""):
            digest.update(chunk)

    return digest.hexdigest()


def normalize_root(root):
    match = re.fullmatch(r"([A-G])([#b]*)", root)

    if not match:
        return None

    letter, accidentals = match.groups()

    value = NOTE_VALUES[letter]
    value += accidentals.count("#")
    value -= accidentals.count("b")

    return NOTES[value % 12]


def reduce_chord(value):
    value = str(value).strip()

    if value == "N":
        return "N"

    if value in ("X", "U", ""):
        return "U"

    match = re.fullmatch(
        r"([A-G][#b]*)(?::([^(/]*))?"
        r"(?:\(([^)]*)\))?(?:/(.+))?",
        value
    )

    if not match:
        return "U"

    root, quality, modifications, bass = match.groups()

    root = normalize_root(root)

    if root is None:
        return "U"

    quality = quality if quality is not None else "maj"

    if quality in MAJOR_QUALITIES:
        reduced = root
        intervals = {"1", "3", "5"}

    elif quality in MINOR_QUALITIES:
        reduced = root + "m"
        intervals = {"1", "b3", "5"}

    elif quality == "" and modifications:
        reduced = None
        intervals = set()

    else:
        return "U"

    if modifications:
        for modification in modifications.split(","):
            modification = modification.strip()

            if modification.startswith("*"):
                intervals.discard(modification[1:])
            else:
                intervals.add(modification)

    if "1" not in intervals:
        return "U"

    if "3" in intervals and "b3" in intervals:
        return "U"

    if reduced is None:
        if "3" in intervals:
            reduced = root
        elif "b3" in intervals:
            reduced = root + "m"
        else:
            return "U"

    if reduced.endswith("m"):
        if "b3" not in intervals:
            return "U"
    else:
        if "3" not in intervals:
            return "U"

    if "b5" in intervals or "#5" in intervals:
        return "U"

    return reduced


def get_annotations(document, namespace):
    return [
        annotation
        for annotation in document.get("annotations", [])
        if annotation.get("namespace") == namespace
    ]


def identify_chord_annotations(document):
    annotations = get_annotations(document, "chord")

    if len(annotations) != 2:
        raise ValueError(
            f"Expected two chord annotations, found {len(annotations)}."
        )

    performed = []

    for annotation in annotations:
        metadata = annotation.get("annotation_metadata", {})

        description = " ".join([
            str(metadata.get("annotation_rules", "")),
            str(metadata.get("data_source", ""))
        ]).lower()

        if (
            "semi-automatic chord transcription" in description
            or "symbolic chord transcription" in description
        ):
            performed.append(annotation)

    if len(performed) != 1:
        raise ValueError(
            "Could not uniquely identify performed chords."
        )

    performed = performed[0]

    planned = next(
        annotation
        for annotation in annotations
        if annotation is not performed
    )

    return planned, performed


def extract_metadata(document, stem):
    parts = stem.split("_")

    player = parts[0] if parts else "unknown"

    performance = (
        parts[-1]
        if len(parts) >= 3
        else "unknown"
    )

    musical_id = (
        parts[1]
        if len(parts) >= 3
        else ""
    )

    style = "Unknown"

    for prefix, name in STYLES.items():
        if musical_id.startswith(prefix):
            style = name
            break

    tempo_annotations = get_annotations(document, "tempo")

    bpm = None

    if tempo_annotations:
        data = tempo_annotations[0].get("data", [])

        if data:
            bpm = float(data[0]["value"])

    beat_annotations = get_annotations(
        document,
        "beat_position"
    )

    beats = []
    time_signature = None

    if beat_annotations:
        data = beat_annotations[0].get("data", [])

        beats = [
            float(item["time"])
            for item in data
        ]

        signatures = {
            (
                item["value"]["num_beats"],
                item["value"]["beat_units"]
            )
            for item in data
            if isinstance(item.get("value"), dict)
            and "num_beats" in item["value"]
            and "beat_units" in item["value"]
        }

        if len(signatures) == 1:
            numerator, denominator = next(iter(signatures))
            time_signature = f"{numerator}/{denominator}"

    key_annotations = get_annotations(document, "key_mode")

    key = None

    if key_annotations:
        data = key_annotations[0].get("data", [])

        if data:
            key = data[0]["value"]

    return {
        "player": player,
        "style": style,
        "performance": performance,
        "musical_id": musical_id,
        "bpm": bpm,
        "beats": beats,
        "time_signature": time_signature,
        "key": key
    }


def build_segments(annotation, duration):
    source = annotation.get("data", [])

    if not isinstance(source, list):
        raise ValueError("Invalid chord annotation format.")

    original_segments = []

    for item in source:
        start = float(item["time"])
        length = float(item["duration"])

        if not math.isfinite(start) or not math.isfinite(length):
            raise ValueError("Non-finite annotation timestamp.")

        if start < -EPSILON or length < 0:
            raise ValueError("Invalid annotation interval.")

        end = start + length

        if start >= duration:
            if start - duration > 0.05:
                raise ValueError("Annotation starts outside audio.")

            continue

        if end > duration + 0.05:
            raise ValueError("Annotation ends outside audio.")

        start = max(0.0, start)
        end = min(duration, end)

        if end - start <= EPSILON:
            continue

        original = str(item["value"])
        reduced = reduce_chord(original)

        original_segments.append({
            "start": start,
            "end": end,
            "original_chord": original,
            "chord": reduced,
            "reviewed": reduced != "U",
            "confidence": item.get("confidence")
        })

    original_segments.sort(key=lambda item: item["start"])

    segments = []
    cursor = 0.0

    for original in original_segments:
        start = original["start"]
        end = original["end"]

        if start < cursor - EPSILON:
            raise ValueError("Overlapping chord annotations.")

        if start > cursor + EPSILON:
            segments.append({
                "start": cursor,
                "end": start,
                "chord": "U",
                "reviewed": False,
                "original_chord": None,
                "exclusion_reason": "annotation_gap"
            })

        else:
            start = cursor

        segment = original.copy()
        segment["start"] = start

        if segment["chord"] == "U":
            segment["exclusion_reason"] = "unsupported_chord"

        segments.append(segment)

        cursor = end

    if cursor < duration - EPSILON:
        segments.append({
            "start": cursor,
            "end": duration,
            "chord": "U",
            "reviewed": False,
            "original_chord": None,
            "exclusion_reason": "annotation_gap"
        })

    elif segments:
        segments[-1]["end"] = duration

    return segments, original_segments


def merge_segments(segments):
    merged = []

    for segment in segments:
        current = {
            "start": segment["start"],
            "end": segment["end"],
            "chord": segment["chord"],
            "reviewed": segment["reviewed"]
        }

        if (
            merged
            and merged[-1]["chord"] == current["chord"]
            and abs(
                merged[-1]["end"] - current["start"]
            ) <= EPSILON
        ):
            merged[-1]["end"] = current["end"]

        else:
            merged.append(current)

    return merged


def calculate_coverage(segments, duration):
    reviewed_duration = 0.0
    unsupported_duration = 0.0
    gap_duration = 0.0

    for segment in segments:
        length = segment["end"] - segment["start"]

        if segment["reviewed"]:
            reviewed_duration += length

        elif segment.get("exclusion_reason") == "annotation_gap":
            gap_duration += length

        else:
            unsupported_duration += length

    return {
        "reviewed_duration": reviewed_duration,
        "reviewed_percentage": (
            reviewed_duration / duration * 100
        ),
        "unsupported_duration": unsupported_duration,
        "gap_duration": gap_duration
    }


def build_reference(
    document,
    annotation,
    annotation_path,
    audio_path,
    audio_info,
    audio_hash,
    metadata,
    reference_kind
):
    duration = float(audio_info.duration)

    detailed_segments, original_segments = build_segments(
        annotation,
        duration
    )

    segments = merge_segments(detailed_segments)

    coverage = calculate_coverage(
        detailed_segments,
        duration
    )

    chords = [
        {
            "start": segment["start"],
            "end": segment["end"],
            "chord": segment["chord"]
        }
        for segment in segments
        if segment["reviewed"]
    ]

    markers = [
        {
            "start": segment["start"],
            "chord": segment["chord"]
        }
        for segment in segments
    ]

    return {
        "schema_version": 2,
        "converter_version": "1.1",
        "name": annotation_path.stem,
        "audio": audio_path.name,
        "audio_path": str(audio_path.resolve()),
        "audio_relative_path": (
            f"../../audio_mono-mic/{audio_path.name}"
        ),
        "sha256": audio_hash,
        "sample_rate": audio_info.samplerate,
        "duration": duration,
        "annotation_duration": document[
            "file_metadata"
        ]["duration"],
        "bpm": metadata["bpm"],
        "time_signature": metadata["time_signature"],
        "beats": [
            beat
            for beat in metadata["beats"]
            if 0 <= beat < duration
        ],
        "key": metadata["key"],
        "reference_type": "dataset",
        "reference_kind": reference_kind,
        "dataset": "GuitarSet",
        "annotation_file": str(annotation_path.resolve()),
        "annotation_metadata": annotation.get(
            "annotation_metadata", {}
        ),
        "dataset_metadata": metadata,
        "complete": (
            coverage["reviewed_duration"]
            >= duration - EPSILON
        ),
        "reviewed": False,
        "reviewed_duration": coverage["reviewed_duration"],
        "reviewed_percentage": coverage["reviewed_percentage"],
        "unsupported_duration": coverage["unsupported_duration"],
        "gap_duration": coverage["gap_duration"],
        "markers": markers,
        "segments": segments,
        "chords": chords,
        "original_segments": original_segments,
        "detailed_segments": detailed_segments
    }


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary = path.with_suffix(".json.tmp")

    with temporary.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=4,
            allow_nan=False
        )

    temporary.replace(path)


def create_statistics():
    return {
        "files": 0,
        "total_duration": 0.0,
        "reviewed_duration": 0.0,
        "unsupported_duration": 0.0,
        "gap_duration": 0.0,
        "original_chords": Counter(),
        "reduced_chords": Counter(),
        "excluded_chords": Counter()
    }


def update_statistics(statistics, reference):
    statistics["files"] += 1

    for key in (
        "total_duration",
        "reviewed_duration",
        "unsupported_duration",
        "gap_duration"
    ):
        source_key = (
            "duration"
            if key == "total_duration"
            else key
        )

        statistics[key] += reference[source_key]

    for segment in reference["original_segments"]:
        duration = segment["end"] - segment["start"]

        original = segment["original_chord"]
        reduced = segment["chord"]

        statistics["original_chords"][original] += duration
        statistics["reduced_chords"][reduced] += duration

        if reduced == "U":
            statistics["excluded_chords"][original] += duration


def finalize_statistics(statistics):
    duration = statistics["total_duration"]

    statistics["coverage"] = (
        statistics["reviewed_duration"] / duration * 100
        if duration else 0.0
    )

    for key in (
        "original_chords",
        "reduced_chords",
        "excluded_chords"
    ):
        statistics[key] = dict(
            statistics[key].most_common()
        )

    return statistics


def print_statistics(name, statistics):
    separator()
    print(name.upper())
    separator()

    print(f"References:           {statistics['files']}")
    print(f"Total duration:       {statistics['total_duration']:.2f}s")
    print(f"Evaluated duration:   {statistics['reviewed_duration']:.2f}s")
    print(f"Unsupported duration: {statistics['unsupported_duration']:.2f}s")
    print(f"Annotation gaps:      {statistics['gap_duration']:.2f}s")
    print(f"Coverage:             {statistics['coverage']:.2f}%")
    print(f"Original chord types: {len(statistics['original_chords'])}")

    print()
    print("REDUCED CHORD DISTRIBUTION")

    for chord, duration in statistics["reduced_chords"].items():
        print(f"{chord:<12}{duration:>12.2f}s")

    print()
    print("TOP EXCLUDED CHORDS")

    for chord, duration in list(
        statistics["excluded_chords"].items()
    )[:15]:
        print(f"{chord:<30}{duration:>12.2f}s")


def main():
    separator()
    print("ARIA - GUITARSET REFERENCE CONVERTER 1.1")
    separator()

    annotations = sorted(
        ANNOTATION_DIR.rglob("*.jams")
    )

    audio_files = sorted(
        AUDIO_DIR.rglob("*.wav")
    )

    if not annotations or not audio_files:
        raise FileNotFoundError(
            "GuitarSet annotations or audio files not found."
        )

    audio_index = {}

    for path in audio_files:
        if path.name in audio_index:
            raise ValueError(
                f"Duplicate audio filename: {path.name}"
            )

        audio_index[path.name] = path

    print(f"Annotations found: {len(annotations)}")
    print(f"Audio files found: {len(audio_files)}")

    statistics = {
        "planned": create_statistics(),
        "performed": create_statistics()
    }

    styles = Counter()
    players = Counter()
    performances = Counter()

    failures = []
    warnings = []
    manifest = []

    separator()
    print("CONVERTING REFERENCES")
    separator()

    for index, annotation_path in enumerate(annotations, 1):
        stem = annotation_path.stem

        try:
            audio_path = audio_index.get(
                f"{stem}_mic.wav"
            )

            if audio_path is None:
                raise FileNotFoundError(
                    f"Matching audio not found: {stem}"
                )

            with annotation_path.open(
                encoding="utf-8"
            ) as file:
                document = json.load(file)

            planned, performed = identify_chord_annotations(
                document
            )

            audio_info = sf.info(str(audio_path))

            if audio_info.duration <= 0:
                raise ValueError("Invalid audio duration.")

            annotation_duration = float(
                document["file_metadata"]["duration"]
            )

            difference = abs(
                annotation_duration - audio_info.duration
            )

            if difference > 0.05:
                raise ValueError(
                    f"Audio duration mismatch: {difference:.4f}s"
                )

            audio_hash = hash_file(audio_path)

            metadata = extract_metadata(document, stem)

            if metadata["style"] == "Unknown":
                warnings.append({
                    "file": stem,
                    "warning": "Unknown style identifier"
                })

            references = {}

            for kind, annotation in (
                ("planned", planned),
                ("performed", performed)
            ):
                references[kind] = build_reference(
                    document,
                    annotation,
                    annotation_path,
                    audio_path,
                    audio_info,
                    audio_hash,
                    metadata,
                    kind
                )

            paths = {}

            for kind, reference in references.items():
                path = (
                    REFERENCE_DIR
                    / kind
                    / f"{stem}.json"
                )

                save_json(path, reference)

                paths[kind] = str(
                    path.relative_to(DATASET_DIR)
                )

            for kind, reference in references.items():
                update_statistics(
                    statistics[kind],
                    reference
                )

            styles[metadata["style"]] += 1
            players[metadata["player"]] += 1
            performances[metadata["performance"]] += 1

            manifest.append({
                "id": stem,
                "audio": str(
                    audio_path.relative_to(DATASET_DIR)
                ),
                "sha256": audio_hash,
                "duration": audio_info.duration,
                "player": metadata["player"],
                "style": metadata["style"],
                "performance": metadata["performance"],
                "references": paths,
                "planned_coverage": references[
                    "planned"
                ]["reviewed_percentage"],
                "performed_coverage": references[
                    "performed"
                ]["reviewed_percentage"]
            })

            print(
                f"[{index:03d}/{len(annotations)}] "
                f"{stem:<30} "
                f"P: {references['planned']['reviewed_percentage']:6.2f}% "
                f"E: {references['performed']['reviewed_percentage']:6.2f}%"
            )

        except Exception as error:
            failures.append({
                "file": annotation_path.name,
                "error": str(error)
            })

            print(
                f"[{index:03d}/{len(annotations)}] "
                f"ERROR {stem}: {error}"
            )

    statistics = {
        kind: finalize_statistics(result)
        for kind, result in statistics.items()
    }

    report = {
        "dataset": "GuitarSet",
        "converter_version": "1.1",
        "annotation_files": len(annotations),
        "audio_files": len(audio_files),
        "converted_recordings": len(manifest),
        "generated_references": len(manifest) * 2,
        "styles": dict(styles),
        "players": dict(players),
        "performances": dict(performances),
        "statistics": statistics,
        "failures": failures,
        "warnings": warnings
    }

    save_json(
        REFERENCE_DIR / "manifest.json",
        manifest
    )

    save_json(
        REFERENCE_DIR / "conversion_report.json",
        report
    )

    for kind, result in statistics.items():
        print_statistics(kind, result)

    separator()
    print("DATASET DISTRIBUTION")
    separator()

    print("Styles:")

    for style, count in styles.items():
        print(f"  {style:<24}{count}")

    print("Players:")

    for player, count in players.items():
        print(f"  {player:<24}{count}")

    print("Performances:")

    for performance, count in performances.items():
        print(f"  {performance:<24}{count}")

    separator()
    print("CONVERSION COMPLETED")
    separator()

    print(f"Converted recordings: {len(manifest)}")
    print(f"Generated references: {len(manifest) * 2}")
    print(f"Failed recordings:    {len(failures)}")
    print(f"Warnings:             {len(warnings)}")
    print(f"Output:               {REFERENCE_DIR}")

    separator()


if __name__ == "__main__":
    main()
