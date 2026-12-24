
import csv
import hashlib
import json
import time
import tkinter as tk

from collections import defaultdict
from pathlib import Path
from tkinter import filedialog

from aria import ARIA


BASE_DIR = Path(__file__).resolve().parent
REFERENCE_DIR = BASE_DIR / "music_references"
REPORT_DIR = REFERENCE_DIR / "reports" / "benchmark_1_1"

NOTES = [
    "C", "C#", "D", "D#", "E", "F",
    "F#", "G", "G#", "A", "A#", "B"
]

LABELS = [
    chord
    for note in NOTES
    for chord in (note, note + "m")
] + ["N", "OTHER"]

ALIASES = {
    "Db": "C#",
    "Eb": "D#",
    "Gb": "F#",
    "Ab": "G#",
    "Bb": "A#",
    "Dbm": "C#m",
    "Ebm": "D#m",
    "Gbm": "F#m",
    "Abm": "G#m",
    "Bbm": "A#m"
}

TRANSITION_TOLERANCE = 0.25
EPSILON = 0.00001


def separator():
    print("=" * 76)


def percentage(value):
    if value is None:
        return "N/A"

    return f"{value:.2f}%"


def ratio(numerator, denominator):
    if denominator <= EPSILON:
        return None

    return numerator / denominator * 100


def format_time(seconds):
    milliseconds = round(seconds * 1000)
    minutes, remainder = divmod(milliseconds, 60000)
    seconds, milliseconds = divmod(remainder, 1000)

    return f"{minutes:02d}:{seconds:02d}.{milliseconds:03d}"


def normalize_chord(chord):
    chord = str(chord).strip()

    if chord == "U":
        return "U"

    chord = ALIASES.get(chord, chord)

    return chord if chord in LABELS else "OTHER"


def chord_root(chord):
    if chord in ("N", "U", "OTHER"):
        return chord

    return chord[:-1] if chord.endswith("m") else chord


def hash_file(path):
    digest = hashlib.sha256()

    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(65536), b""):
            digest.update(chunk)

    return digest.hexdigest()


def select_file(title, directory, filetypes):
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)

    try:
        return filedialog.askopenfilename(
            parent=root,
            title=title,
            initialdir=str(directory),
            filetypes=filetypes
        )
    finally:
        root.destroy()


def locate_audio(reference, reference_path):
    expected_hash = reference.get("sha256")

    if not expected_hash:
        raise ValueError("Reference does not contain an audio hash.")

    filename = Path(reference.get("audio", "")).name
    candidates = []

    if reference.get("audio_path"):
        candidates.append(Path(reference["audio_path"]))

    if reference.get("audio_relative_path"):
        candidates.append(
            reference_path.parent
            / reference["audio_relative_path"]
        )

    if filename:
        candidates.extend([
            reference_path.parent / filename,
            BASE_DIR / filename,
            BASE_DIR / "songs" / filename
        ])

        songs_dir = BASE_DIR / "songs"

        if songs_dir.exists():
            candidates.extend(songs_dir.rglob(filename))

    checked = set()

    for candidate in candidates:
        try:
            candidate = candidate.resolve()

            if candidate in checked:
                continue

            checked.add(candidate)

            if candidate.is_file():
                if hash_file(candidate) == expected_hash:
                    return candidate

        except OSError:
            continue

    while True:
        selected = select_file(
            "ARIA - Select matching audio",
            BASE_DIR,
            [
                ("Audio", "*.mp3 *.wav *.flac *.ogg *.m4a"),
                ("All files", "*.*")
            ]
        )

        if not selected:
            raise RuntimeError("Audio selection cancelled.")

        path = Path(selected).resolve()

        if hash_file(path) == expected_hash:
            return path

        print("Audio hash mismatch. Select the original file.")


def validate_segments(source, duration, reference=False):
    import math

    segments = []

    for item in source:
        start = float(item["start"])
        end = float(item["end"])

        if not math.isfinite(start) or not math.isfinite(end):
            raise ValueError("Invalid segment timestamp.")

        if start < -EPSILON or end > duration + 0.01:
            raise ValueError("Segment outside audio duration.")

        start = max(0.0, start)
        end = min(duration, end)

        if end <= start:
            raise ValueError("Invalid segment duration.")

        chord = normalize_chord(item["chord"])

        if reference:
            if item.get("reviewed") is False:
                chord = "U"

            if chord == "OTHER":
                raise ValueError(
                    f"Unsupported reference chord: {item['chord']}"
                )

        elif chord == "U":
            chord = "OTHER"

        segments.append({
            "start": start,
            "end": end,
            "chord": chord
        })

    segments.sort(key=lambda item: item["start"])

    merged = []

    for segment in segments:
        if merged:
            previous = merged[-1]

            if segment["start"] < previous["end"] - EPSILON:
                raise ValueError("Overlapping segments.")

            if (
                abs(segment["start"] - previous["end"]) <= EPSILON
                and segment["chord"] == previous["chord"]
            ):
                previous["end"] = segment["end"]
                continue

        merged.append(segment.copy())

    return merged


def load_reference(path):
    with path.open(encoding="utf-8") as file:
        reference = json.load(file)

    if reference.get("schema_version") != 2:
        raise ValueError(
            "Open and save this reference using Editor 1.1 first."
        )

    if reference.get("reference_type") != "manual":
        raise ValueError("Expected a manual reference.")

    duration = float(reference["duration"])

    if not 0 < duration < float("inf"):
        raise ValueError("Invalid audio duration.")

    source = reference.get("segments")

    if source is None:
        raise ValueError("Reference does not contain segments.")

    segments = validate_segments(
        source,
        duration,
        reference=True
    )

    annotated = [
        segment
        for segment in segments
        if segment["chord"] != "U"
    ]

    if not annotated:
        raise ValueError("Reference has no annotated intervals.")

    return reference, segments


def label_at(segments, timestamp, default):
    for segment in segments:
        if segment["start"] <= timestamp < segment["end"]:
            return segment["chord"]

        if segment["start"] > timestamp:
            break

    return default


def evaluate_harmony(reference, prediction, duration):
    boundaries = {0.0, duration}

    for segment in reference + prediction:
        boundaries.add(segment["start"])
        boundaries.add(segment["end"])

    boundaries = sorted(boundaries)

    confusion = {
        expected: {
            predicted: 0.0
            for predicted in LABELS
        }
        for expected in LABELS
    }

    errors = []

    totals = defaultdict(float)

    for start, end in zip(boundaries[:-1], boundaries[1:]):
        length = end - start

        if length <= EPSILON:
            continue

        midpoint = (start + end) / 2

        expected = label_at(reference, midpoint, "U")

        if expected == "U":
            totals["ignored"] += length
            continue

        predicted = label_at(prediction, midpoint, "OTHER")

        confusion[expected][predicted] += length
        totals["evaluated"] += length

        if expected == predicted:
            totals["correct"] += length

        if expected == "N":
            totals["silence"] += length

            if predicted == "N":
                totals["correct_silence"] += length
            else:
                totals["false_detection"] += length

        else:
            totals["harmonic"] += length

            if expected == predicted:
                totals["correct_harmonic"] += length

            if chord_root(expected) == chord_root(predicted):
                totals["correct_root"] += length

            if predicted == "N":
                totals["false_rejection"] += length

        if expected != predicted:
            if (
                errors
                and errors[-1]["expected"] == expected
                and errors[-1]["predicted"] == predicted
                and abs(errors[-1]["end"] - start) <= EPSILON
            ):
                errors[-1]["end"] = end

            else:
                errors.append({
                    "start": start,
                    "end": end,
                    "expected": expected,
                    "predicted": predicted
                })

    for error in errors:
        error["duration"] = round(
            error["end"] - error["start"], 4
        )

        error["start"] = round(error["start"], 4)
        error["end"] = round(error["end"], 4)

    metrics = {
        "overall_accuracy": ratio(
            totals["correct"],
            totals["evaluated"]
        ),
        "chord_accuracy": ratio(
            totals["correct_harmonic"],
            totals["harmonic"]
        ),
        "root_accuracy": ratio(
            totals["correct_root"],
            totals["harmonic"]
        ),
        "silence_accuracy": ratio(
            totals["correct_silence"],
            totals["silence"]
        ),
        "false_rejection": ratio(
            totals["false_rejection"],
            totals["harmonic"]
        ),
        "false_detection": ratio(
            totals["false_detection"],
            totals["silence"]
        ),
        "annotation_coverage": ratio(
            totals["evaluated"],
            duration
        )
    }

    class_metrics = []

    for chord in LABELS:
        expected_duration = sum(
            confusion[chord].values()
        )

        predicted_duration = sum(
            confusion[label][chord]
            for label in LABELS
        )

        correct_duration = confusion[chord][chord]

        if (
            expected_duration <= EPSILON
            and predicted_duration <= EPSILON
        ):
            continue

        precision = ratio(
            correct_duration,
            predicted_duration
        )

        recall = ratio(
            correct_duration,
            expected_duration
        )

        f1 = ratio(2 * correct_duration, expected_duration + predicted_duration)

        class_metrics.append({
            "chord": chord,
            "expected_duration": expected_duration,
            "predicted_duration": predicted_duration,
            "correct_duration": correct_duration,
            "precision": precision,
            "recall": recall,
            "f1": f1
        })

    return metrics, dict(totals), confusion, class_metrics, errors


def annotated_regions(reference):
    regions = []

    for segment in reference:
        if segment["chord"] == "U":
            continue

        if (
            regions
            and abs(regions[-1][1] - segment["start"]) <= EPSILON
        ):
            regions[-1][1] = segment["end"]

        else:
            regions.append([
                segment["start"],
                segment["end"]
            ])

    return regions


def extract_transitions(segments):
    transitions = []

    for previous, current in zip(segments[:-1], segments[1:]):
        if abs(previous["end"] - current["start"]) > EPSILON:
            continue

        if previous["chord"] == current["chord"]:
            continue

        if "U" in (previous["chord"], current["chord"]):
            continue

        transitions.append({
            "time": current["start"],
            "from": previous["chord"],
            "to": current["chord"]
        })

    return transitions


def evaluate_transitions(reference, prediction):
    regions = annotated_regions(reference)

    def inside_region(timestamp):
        return any(
            start + TRANSITION_TOLERANCE
            <= timestamp
            <= end - TRANSITION_TOLERANCE
            for start, end in regions
        )

    expected = [
        transition
        for transition in extract_transitions(reference)
        if inside_region(transition["time"])
    ]

    predicted = [
        transition
        for transition in extract_transitions(prediction)
        if inside_region(transition["time"])
    ]

    def match_events(harmonic):
        groups = defaultdict(lambda: ([], []))
        for side, events in enumerate((expected, predicted)):
            for index, event in enumerate(events):
                key = (event["from"], event["to"]) if harmonic else None
                groups[key][side].append(index)

        pairs = []
        for left, right in groups.values():
            n, m = len(left), len(right)
            scores = [[(0, 0.0)] * (m + 1) for _ in range(n + 1)]
            moves = [bytearray(m + 1) for _ in range(n + 1)]
            for i in range(1, n + 1):
                for j in range(1, m + 1):
                    best = scores[i - 1][j]
                    move = 1
                    if scores[i][j - 1] > best:
                        best = scores[i][j - 1]
                        move = 2
                    delta = abs(expected[left[i - 1]]["time"] - predicted[right[j - 1]]["time"])
                    if delta <= TRANSITION_TOLERANCE + EPSILON:
                        count, cost = scores[i - 1][j - 1]
                        candidate = (count + 1, cost - delta)
                        if candidate >= best:
                            best, move = candidate, 3
                    scores[i][j] = best
                    moves[i][j] = move
            i, j = n, m
            while i and j:
                move = moves[i][j]
                if move == 3:
                    pairs.append((left[i - 1], right[j - 1]))
                    i -= 1
                    j -= 1
                elif move == 1:
                    i -= 1
                else:
                    j -= 1

        matched_expected = {i for i, j in pairs}
        matched_predicted = {j for i, j in pairs}
        matched = len(pairs)
        timing_error = sum(abs(expected[i]["time"] - predicted[j]["time"]) for i, j in pairs)
        return {
            "tolerance_seconds": TRANSITION_TOLERANCE,
            "boundary_exclusion_seconds": TRANSITION_TOLERANCE,
            "expected": len(expected),
            "predicted": len(predicted),
            "matched": matched,
            "precision": ratio(matched, len(predicted)),
            "recall": ratio(matched, len(expected)),
            "f1": ratio(2 * matched, len(expected) + len(predicted)),
            "mean_timing_error_ms": timing_error / matched * 1000 if matched else None,
            "missed": [event for i, event in enumerate(expected) if i not in matched_expected],
            "unexpected": [event for j, event in enumerate(predicted) if j not in matched_predicted]
        }

    result = match_events(True)
    result["temporal"] = match_events(False)
    return result


def export_reports(report, confusion, errors, directory):
    directory.mkdir(parents=True, exist_ok=True)

    with (directory / "benchmark.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(
            report,
            file,
            ensure_ascii=False,
            indent=4,
            allow_nan=False
        )

    with (directory / "confusion_matrix.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as file:
        writer = csv.writer(file)

        writer.writerow(["EXPECTED/PREDICTED"] + LABELS)

        for expected in LABELS:
            writer.writerow(
                [expected] + [
                    round(confusion[expected][predicted], 4)
                    for predicted in LABELS
                ]
            )

    with (directory / "errors.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "start",
                "end",
                "duration",
                "expected",
                "predicted"
            ]
        )

        writer.writeheader()
        writer.writerows(errors)


def main():
    REFERENCE_DIR.mkdir(exist_ok=True)

    separator()
    print("ARIA REAL BENCHMARK - MANUAL REFERENCE EVALUATION")
    separator()

    selected = select_file(
        "ARIA - Select manual reference",
        REFERENCE_DIR,
        [("JSON files", "*.json")]
    )

    if not selected:
        print("Evaluation cancelled.")
        return

    reference_path = Path(selected).resolve()

    reference, reference_segments = load_reference(
        reference_path
    )

    audio_path = locate_audio(
        reference,
        reference_path
    )

    duration = float(reference["duration"])

    print(f"Reference: {reference_path.name}")
    print(f"Audio:     {audio_path.name}")
    print(f"Duration:  {format_time(duration)}")
    print("SHA-256:   VERIFIED")

    separator()
    print("REFERENCE VALIDATION")
    separator()

    if reference.get("reviewed") is not True:
        print("WARNING: Reference has not been independently verified.")
        print("Results are provisional and may not represent real accuracy.")

    annotated_duration = sum(
        segment["end"] - segment["start"]
        for segment in reference_segments
        if segment["chord"] != "U"
    )

    print(f"Annotated audio: {annotated_duration:.2f}s")
    print(
        f"Coverage:        "
        f"{percentage(ratio(annotated_duration, duration))}"
    )

    separator()
    print("RUNNING ARIA")
    separator()

    analyzer = ARIA(BASE_DIR)

    started = time.perf_counter()

    prediction, prediction_path = analyzer.analyze(
        audio_path,
        progress=lambda message: print(message, flush=True)
    )

    processing_time = time.perf_counter() - started

    predicted_duration = float(prediction["duration"])

    if abs(predicted_duration - duration) > 0.05:
        raise ValueError(
            "Reference and prediction durations do not match."
        )

    prediction_segments = validate_segments(
        prediction["chords"],
        duration
    )

    metrics, totals, confusion, class_metrics, errors = (
        evaluate_harmony(
            reference_segments,
            prediction_segments,
            duration
        )
    )

    transitions = evaluate_transitions(
        reference_segments,
        prediction_segments
    )

    version = str(
        prediction["analyzer"]["version"]
    )

    separator()
    print(f"ARIA {version} - REAL BENCHMARK RESULTS")
    separator()

    print(f"Total audio:          {duration:.2f}s")
    print(f"Evaluated audio:      {totals.get('evaluated', 0):.2f}s")
    print(f"Ignored audio:        {totals.get('ignored', 0):.2f}s")
    print(f"Annotation coverage:  {percentage(metrics['annotation_coverage'])}")
    print()
    print(f"Overall accuracy:     {percentage(metrics['overall_accuracy'])}")
    print(f"Chord accuracy:       {percentage(metrics['chord_accuracy'])}")
    print(f"Root accuracy:        {percentage(metrics['root_accuracy'])}")
    print(f"Silence accuracy:     {percentage(metrics['silence_accuracy'])}")
    print(f"False rejection:      {percentage(metrics['false_rejection'])}")
    print(f"False detection:      {percentage(metrics['false_detection'])}")
    print(f"Processing time:      {processing_time:.2f}s")

    separator()
    print("TRANSITION EVALUATION")
    separator()

    print(f"Expected transitions:  {transitions['expected']}")
    print(f"Predicted transitions: {transitions['predicted']}")
    print(f"Matched transitions:   {transitions['matched']}")
    print(f"Precision:             {percentage(transitions['precision'])}")
    print(f"Recall:                {percentage(transitions['recall'])}")
    print(f"Transition F1:         {percentage(transitions['f1'])}")

    timing_error = transitions["mean_timing_error_ms"]

    print(
        "Mean timing error:     "
        + (
            f"{timing_error:.2f}ms"
            if timing_error is not None
            else "N/A"
        )
    )

    separator()
    print("ACCURACY BY CHORD")
    separator()

    print(
        f"{'CHORD':<10}"
        f"{'EXPECTED':<14}"
        f"{'PREDICTED':<14}"
        f"{'PRECISION':<14}"
        f"{'RECALL':<12}"
        f"{'F1':<10}"
    )

    for item in class_metrics:
        print(
            f"{item['chord']:<10}"
            f"{item['expected_duration']:<14.2f}"
            f"{item['predicted_duration']:<14.2f}"
            f"{percentage(item['precision']):<14}"
            f"{percentage(item['recall']):<12}"
            f"{percentage(item['f1']):<10}"
        )

    separator()
    print("HARMONIC ERRORS")
    separator()

    print(
        f"{'START':<16}"
        f"{'END':<16}"
        f"{'EXPECTED':<14}"
        f"{'PREDICTED':<14}"
        f"{'DURATION':<10}"
    )

    for error in errors:
        print(
            f"{format_time(error['start']):<16}"
            f"{format_time(error['end']):<16}"
            f"{error['expected']:<14}"
            f"{error['predicted']:<14}"
            f"{error['duration']:<10.3f}"
        )

    report = {
        "benchmark": "ARIA Real Benchmark",
        "schema_version": 1,
        "benchmark_version": "1.1",
        "analyzer_version": version,
        "reference_file": str(reference_path),
        "prediction_file": str(prediction_path),
        "audio_file": str(audio_path),
        "sha256": reference["sha256"],
        "reference_verified": reference.get("reviewed") is True,
        "duration": duration,
        "processing_time": processing_time,
        "metrics": metrics,
        "totals": totals,
        "transitions": transitions,
        "class_metrics": class_metrics,
        "errors": errors,
        "confusion_matrix": confusion,
        "rhythm": {
            "reference_bpm": reference.get("bpm"),
            "predicted_bpm": prediction.get("bpm"),
            "evaluated": False
        }
    }

    directory = (
        REPORT_DIR
        / f"v{version}"
        / (
            reference_path.stem
            + "_"
            + hash_file(reference_path)[:12]
        )
    )

    export_reports(
        report,
        confusion,
        errors,
        directory
    )

    separator()
    print("BENCHMARK COMPLETED")
    print(f"Reports: {directory}")

    if not report["reference_verified"]:
        print("STATUS: PROVISIONAL - UNVERIFIED REFERENCE")

    separator()


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"ERROR: {error}")
        raise
