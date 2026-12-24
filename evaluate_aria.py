import csv
import json
import time
import numpy as np

from pathlib import Path
from aria import ARIA


BASE_DIR = Path(__file__).resolve().parent
TEST_DIR = BASE_DIR / "aria_tests"
REPORT_DIR = TEST_DIR / "reports"

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

NOTES = [
    "C", "C#", "D", "D#", "E", "F",
    "F#", "G", "G#", "A", "A#", "B"
]

LABELS = [
    chord
    for note in NOTES
    for chord in (note, note + "m")
] + ["N", "OTHER"]

LABEL_INDEX = {
    label: index
    for index, label in enumerate(LABELS)
}


def normalize_label(chord):
    aliases = {
        "Db": "C#",
        "Eb": "D#",
        "Gb": "F#",
        "Ab": "G#",
        "Bb": "A#"
    }

    if chord == "N":
        return chord

    root = chord[:2] if (
        len(chord) > 1
        and chord[1] in ("#", "b")
    ) else chord[:1]

    suffix = chord[len(root):]

    return aliases.get(root, root) + suffix


def get_root(chord):
    chord = normalize_label(chord)

    if chord == "N":
        return None

    if len(chord) > 1 and chord[1] == "#":
        return chord[:2]

    return chord[:1]


def get_chord_at(segments, timestamp):
    for segment in segments:
        if segment["start"] <= timestamp < segment["end"]:
            return normalize_label(
                segment["chord"]
            )

    return "N"


def get_boundaries(reference, prediction, duration):
    boundaries = {0.0, duration}

    for segment in reference + prediction:
        boundaries.add(
            max(
                0.0,
                min(duration, segment["start"])
            )
        )

        boundaries.add(
            max(
                0.0,
                min(duration, segment["end"])
            )
        )

    return sorted(boundaries)


def get_transitions(segments):
    transitions = []

    previous = None

    for segment in segments:
        chord = normalize_label(
            segment["chord"]
        )

        if previous is not None and chord != previous:
            transitions.append({
                "time": segment["start"],
                "from": previous,
                "to": chord
            })

        previous = chord

    return transitions


def percentage(numerator, denominator):
    if denominator <= 0:
        return None

    return round(
        numerator / denominator * 100,
        2
    )


def evaluate_transitions(
    reference,
    prediction,
    tolerance=0.25
):
    expected = get_transitions(reference)
    detected = get_transitions(prediction)

    candidates = []

    for ref_index, ref in enumerate(expected):
        for pred_index, pred in enumerate(detected):
            if (
                ref["from"] != pred["from"]
                or ref["to"] != pred["to"]
            ):
                continue

            error = abs(
                ref["time"] - pred["time"]
            )

            if error <= tolerance:
                candidates.append((
                    error,
                    ref_index,
                    pred_index
                ))

    candidates.sort()

    matched_reference = set()
    matched_prediction = set()
    errors = []

    for error, ref_index, pred_index in candidates:
        if (
            ref_index in matched_reference
            or pred_index in matched_prediction
        ):
            continue

        matched_reference.add(ref_index)
        matched_prediction.add(pred_index)

        errors.append(error)

    matched = len(errors)

    precision = percentage(
        matched,
        len(detected)
    )

    recall = percentage(
        matched,
        len(expected)
    )

    f1 = None

    if precision is not None and recall is not None:
        f1 = (
            round(
                2 * precision * recall
                / (precision + recall),
                2
            )
            if precision + recall > 0
            else 0.0
        )

    return {
        "expected": len(expected),
        "detected": len(detected),
        "matched": matched,
        "false_transitions": len(detected) - matched,
        "missed_transitions": len(expected) - matched,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_error_ms": (
            round(float(np.mean(errors)) * 1000, 2)
            if errors
            else None
        ),
        "tolerance_ms": tolerance * 1000
    }


def evaluate_beats(reference, prediction, tolerance=0.07):
    candidates = []

    for ref_index, ref in enumerate(reference):
        for pred_index, pred in enumerate(prediction):
            error = abs(ref - pred)

            if error <= tolerance:
                candidates.append((
                    error,
                    ref_index,
                    pred_index
                ))

    candidates.sort()

    used_reference = set()
    used_prediction = set()

    errors = []

    for error, ref_index, pred_index in candidates:
        if (
            ref_index in used_reference
            or pred_index in used_prediction
        ):
            continue

        used_reference.add(ref_index)
        used_prediction.add(pred_index)

        errors.append(error)

    matched = len(errors)

    precision = percentage(
        matched,
        len(prediction)
    )

    recall = percentage(
        matched,
        len(reference)
    )

    f1 = None

    if precision is not None and recall is not None:
        f1 = (
            round(
                2 * precision * recall
                / (precision + recall),
                2
            )
            if precision + recall > 0
            else 0.0
        )

    return {
        "expected": len(reference),
        "detected": len(prediction),
        "matched": matched,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_error_ms": (
            round(float(np.mean(errors)) * 1000, 2)
            if errors
            else None
        )
    }


def evaluate_harmony(reference, prediction, duration):
    boundaries = get_boundaries(
        reference,
        prediction,
        duration
    )

    confusion = np.zeros(
        (len(LABELS), len(LABELS)),
        dtype=np.float64
    )

    totals = {
        "duration": duration,
        "correct": 0.0,
        "harmonic_duration": 0.0,
        "harmonic_correct": 0.0,
        "root_correct": 0.0,
        "silence_duration": 0.0,
        "silence_correct": 0.0,
        "false_rejection": 0.0,
        "false_detection": 0.0
    }

    for start, end in zip(
        boundaries[:-1],
        boundaries[1:]
    ):
        interval = end - start

        if interval <= 0:
            continue

        midpoint = (start + end) / 2

        expected = get_chord_at(
            reference,
            midpoint
        )

        detected = get_chord_at(
            prediction,
            midpoint
        )

        expected_index = LABEL_INDEX.get(
            expected,
            LABEL_INDEX["OTHER"]
        )

        detected_index = LABEL_INDEX.get(
            detected,
            LABEL_INDEX["OTHER"]
        )

        confusion[
            expected_index,
            detected_index
        ] += interval

        if expected == detected:
            totals["correct"] += interval

        if expected == "N":
            totals["silence_duration"] += interval

            if detected == "N":
                totals["silence_correct"] += interval

            else:
                totals["false_detection"] += interval

        else:
            totals["harmonic_duration"] += interval

            if expected == detected:
                totals["harmonic_correct"] += interval

            if get_root(expected) == get_root(detected):
                totals["root_correct"] += interval

            if detected == "N":
                totals["false_rejection"] += interval

    return totals, confusion


def calculate_metrics(totals):
    return {
        "overall_accuracy": percentage(
            totals["correct"],
            totals["duration"]
        ),
        "chord_accuracy": percentage(
            totals["harmonic_correct"],
            totals["harmonic_duration"]
        ),
        "root_accuracy": percentage(
            totals["root_correct"],
            totals["harmonic_duration"]
        ),
        "silence_accuracy": percentage(
            totals["silence_correct"],
            totals["silence_duration"]
        ),
        "false_rejection_rate": percentage(
            totals["false_rejection"],
            totals["harmonic_duration"]
        ),
        "false_detection_rate": percentage(
            totals["false_detection"],
            totals["silence_duration"]
        )
    }


def calculate_class_metrics(confusion):
    result = []

    for index, label in enumerate(LABELS):
        expected = float(
            np.sum(confusion[index])
        )

        predicted = float(
            np.sum(confusion[:, index])
        )

        correct = float(
            confusion[index, index]
        )

        if expected == 0 and predicted == 0:
            continue

        result.append({
            "chord": label,
            "expected_duration": round(expected, 4),
            "predicted_duration": round(predicted, 4),
            "correct_duration": round(correct, 4),
            "precision": percentage(
                correct,
                predicted
            ),
            "recall": percentage(
                correct,
                expected
            )
        })

    return result


def save_confusion_matrix(confusion, path):
    with path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:
        writer = csv.writer(file)

        writer.writerow(
            ["EXPECTED/PREDICTED"] + LABELS
        )

        for index, label in enumerate(LABELS):
            writer.writerow(
                [label] + [
                    round(float(value), 4)
                    for value in confusion[index]
                ]
            )


def format_metric(value):
    if value is None:
        return "N/A"

    return f"{value:.2f}%"


def print_metrics(metrics):
    print(
        "  Overall accuracy:    "
        + format_metric(
            metrics["overall_accuracy"]
        )
    )

    print(
        "  Chord accuracy:      "
        + format_metric(
            metrics["chord_accuracy"]
        )
    )

    print(
        "  Root accuracy:       "
        + format_metric(
            metrics["root_accuracy"]
        )
    )

    print(
        "  Silence accuracy:    "
        + format_metric(
            metrics["silence_accuracy"]
        )
    )

    print(
        "  False rejection:     "
        + format_metric(
            metrics["false_rejection_rate"]
        )
    )

    print(
        "  False detection:     "
        + format_metric(
            metrics["false_detection_rate"]
        )
    )


def evaluate_test(reference_path, analyzer):
    with reference_path.open(
        "r",
        encoding="utf-8"
    ) as file:
        reference = json.load(file)

    audio_path = TEST_DIR / reference["audio"]

    start = time.perf_counter()

    prediction, output_path = analyzer.analyze(
        audio_path
    )

    elapsed = time.perf_counter() - start

    totals, confusion = evaluate_harmony(
        reference["chords"],
        prediction["chords"],
        reference["duration"]
    )

    metrics = calculate_metrics(totals)

    transitions = evaluate_transitions(
        reference["chords"],
        prediction["chords"]
    )

    beats = evaluate_beats(
        reference["beats"],
        prediction["beats"]
    )

    bpm_error = abs(
        prediction["bpm"] - reference["bpm"]
    )

    octave_adjusted_error = min(
        abs(prediction["bpm"] * factor - reference["bpm"])
        for factor in (0.5, 1.0, 2.0)
    )

    version = prediction["analyzer"]["version"]

    report = {
        "test": reference["name"],
        "aria_version": version,
        "duration": reference["duration"],
        "processing_time": round(elapsed, 4),
        "expected_bpm": reference["bpm"],
        "predicted_bpm": prediction["bpm"],
        "bpm_error": round(bpm_error, 4),
        "octave_adjusted_bpm_error": round(
            octave_adjusted_error,
            4
        ),
        "metrics": metrics,
        "totals": totals,
        "transitions": transitions,
        "beats": beats,
        "class_metrics": calculate_class_metrics(
            confusion
        ),
        "prediction_file": str(output_path)
    }

    return report, confusion


def main():
    print("=" * 76)
    print("ARIA BENCHMARK - AUTOMATED EVALUATION")
    print("=" * 76)

    references = sorted(
        TEST_DIR.glob("[0-9][0-9]_*.json")
    )

    if not references:
        print("Nenhum teste encontrado.")
        print("Execute generate_aria_tests.py primeiro.")
        return

    analyzer = ARIA(BASE_DIR)

    global_confusion = np.zeros(
        (len(LABELS), len(LABELS)),
        dtype=np.float64
    )

    global_totals = {}

    reports = []

    for index, reference_path in enumerate(references):
        print()
        print(
            f"[{index + 1}/{len(references)}] "
            f"{reference_path.stem}",
            flush=True
        )

        report, confusion = evaluate_test(
            reference_path,
            analyzer
        )

        reports.append(report)

        global_confusion += confusion

        for key, value in report["totals"].items():
            global_totals[key] = (
                global_totals.get(key, 0.0)
                + value
            )

        print_metrics(report["metrics"])

        print(
            "  Transition F1:       "
            + format_metric(
                report["transitions"]["f1"]
            )
        )

        print(
            "  Beat F1:             "
            + format_metric(
                report["beats"]["f1"]
            )
        )

        print(
            f"  BPM:                 "
            f"{report['predicted_bpm']:.2f}"
            f" / {report['expected_bpm']}"
        )

        print(
            f"  Processing time:     "
            f"{report['processing_time']:.2f}s"
        )

    version = reports[0]["aria_version"]

    global_metrics = calculate_metrics(
        global_totals
    )

    global_classes = calculate_class_metrics(
        global_confusion
    )

    total_processing_time = sum(
        report["processing_time"]
        for report in reports
    )

    summary = {
        "aria_version": version,
        "tests": len(reports),
        "total_duration": global_totals["duration"],
        "total_processing_time": round(
            total_processing_time,
            4
        ),
        "global_metrics": global_metrics,
        "global_totals": global_totals,
        "class_metrics": global_classes,
        "results": reports
    }

    version_dir = REPORT_DIR / f"v{version}"

    version_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    with (version_dir / "benchmark.json").open(
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            summary,
            file,
            indent=4
        )

    save_confusion_matrix(
        global_confusion,
        version_dir / "confusion_matrix.csv"
    )

    print()
    print("=" * 76)
    print(f"ARIA {version} - GLOBAL RESULTS")
    print("=" * 76)

    print_metrics(global_metrics)

    print(
        f"  Total audio:         "
        f"{global_totals['duration']:.2f}s"
    )

    print(
        f"  Total processing:    "
        f"{total_processing_time:.2f}s"
    )

    print()
    print("=" * 76)
    print("ACCURACY BY CHORD")
    print("=" * 76)

    print(
        f"{'CHORD':<10}"
        f"{'EXPECTED':<14}"
        f"{'PREDICTED':<14}"
        f"{'PRECISION':<14}"
        f"{'RECALL'}"
    )

    for item in global_classes:
        print(
            f"{item['chord']:<10}"
            f"{item['expected_duration']:<14.2f}"
            f"{item['predicted_duration']:<14.2f}"
            f"{format_metric(item['precision']):<14}"
            f"{format_metric(item['recall'])}"
        )

    print()
    print("=" * 76)
    print("BENCHMARK COMPLETED")
    print(f"Reports: {version_dir}")
    print("=" * 76)


if __name__ == "__main__":
    main()