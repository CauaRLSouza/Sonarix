
import argparse
import csv
import hashlib
import json
import math
import re
import time

from collections import defaultdict
from pathlib import Path

from aria import ARIA

from evaluate_aria_real import (
    LABELS,
    EPSILON,
    hash_file,
    ratio,
    percentage,
    chord_root,
    label_at,
    validate_segments,
    evaluate_harmony,
    evaluate_transitions
)


BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "aria_datasets" / "guitarset"
REFERENCE_DIR = DATASET_DIR / "references_v1_1"
REPORT_DIR = DATASET_DIR / "reports"
MANIFEST_PATH = REFERENCE_DIR / "manifest.json"

BENCHMARK_VERSION = "1.1"
BEAT_TOLERANCE = 0.07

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

SPLITS = {
    "development": {"00", "01", "02", "03"},
    "validation": {"04"},
    "test": {"05"}
}

CATEGORIES = [
    "comp_performed",
    "comp_planned",
    "solo_planned"
]


def separator():
    print("=" * 88)


def load_json(path):
    with Path(path).open(encoding="utf-8") as file:
        return json.load(file)


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary = path.with_suffix(".json.tmp")

    with temporary.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=2,
            allow_nan=False
        )

    temporary.replace(path)


def get_signature():
    digest = hashlib.sha256()

    for filename in (
        "aria.py",
        "evaluate_aria_real.py",
        "evaluate_guitarset.py"
    ):
        path = BASE_DIR / filename

        digest.update(filename.encode())
        digest.update(hash_file(path).encode())

    digest.update(hash_file(MANIFEST_PATH).encode())

    return digest.hexdigest()[:16]


def get_reference_path(entry, kind):
    return DATASET_DIR / entry["references"][kind]


def load_reference(entry, kind):
    path = get_reference_path(entry, kind)
    reference = load_json(path)

    if reference.get("schema_version") != 2:
        raise ValueError("Invalid reference schema.")

    if reference.get("reference_type") != "dataset":
        raise ValueError("Expected a dataset reference.")

    if reference.get("dataset") != "GuitarSet":
        raise ValueError("Unexpected reference dataset.")

    if reference.get("reference_kind") != kind:
        raise ValueError("Reference kind mismatch.")

    if reference.get("sha256") != entry["sha256"]:
        raise ValueError("Reference audio hash mismatch.")

    duration = float(reference["duration"])

    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Invalid reference duration.")

    if abs(duration - float(entry["duration"])) > 0.05:
        raise ValueError("Manifest duration mismatch.")

    segments = validate_segments(
        reference["segments"],
        duration,
        reference=True
    )

    return reference, segments


def original_root(chord):
    if chord is None:
        return "U"

    chord = str(chord).strip()

    if chord == "N":
        return "N"

    match = re.match(r"^([A-G])([#b]*)(?=:|/|$)", chord)

    if not match:
        return "U"

    letter, accidentals = match.groups()

    value = NOTE_VALUES[letter]
    value += accidentals.count("#")
    value -= accidentals.count("b")

    return NOTES[value % 12]


def evaluate_extended_roots(reference, prediction, duration):
    original_segments = []

    for item in reference["original_segments"]:
        root = original_root(item["original_chord"])

        original_segments.append({
            "start": float(item["start"]),
            "end": float(item["end"]),
            "chord": root
        })

    original_segments.sort(key=lambda item: item["start"])

    boundaries = {0.0, duration}

    for segment in original_segments + prediction:
        boundaries.add(
            max(0.0, min(duration, segment["start"]))
        )
        boundaries.add(
            max(0.0, min(duration, segment["end"]))
        )

    boundaries = sorted(boundaries)

    evaluated = 0.0
    correct = 0.0
    rejected = 0.0

    confusion = {
        expected: {
            predicted: 0.0
            for predicted in NOTES + ["N", "OTHER"]
        }
        for expected in NOTES
    }

    for start, end in zip(boundaries[:-1], boundaries[1:]):
        length = end - start

        if length <= EPSILON:
            continue

        midpoint = (start + end) / 2

        expected = label_at(
            original_segments,
            midpoint,
            "U"
        )

        if expected not in NOTES:
            continue

        predicted = chord_root(
            label_at(prediction, midpoint, "OTHER")
        )

        if predicted not in NOTES + ["N"]:
            predicted = "OTHER"

        evaluated += length
        confusion[expected][predicted] += length

        if expected == predicted:
            correct += length

        if predicted == "N":
            rejected += length

    return {
        "evaluated_duration": evaluated,
        "correct_duration": correct,
        "rejected_duration": rejected,
        "accuracy": ratio(correct, evaluated),
        "coverage": ratio(evaluated, duration),
        "false_rejection": ratio(rejected, evaluated),
        "confusion_matrix": confusion
    }


def positive_number(value):
    try:
        value = float(value)

        if math.isfinite(value) and value > 0:
            return value

    except (ValueError, TypeError):
        pass

    return None


def clean_beats(source, duration):
    beats = []

    for item in source or []:
        try:
            value = float(item)

            if math.isfinite(value) and 0 <= value < duration:
                beats.append(value)

        except (ValueError, TypeError):
            continue

    return sorted(set(beats))


def match_beats(expected, predicted):
    i = 0
    j = 0

    errors = []

    while i < len(expected) and j < len(predicted):
        difference = predicted[j] - expected[i]

        if abs(difference) <= BEAT_TOLERANCE:
            errors.append(abs(difference))
            i += 1
            j += 1

        elif difference < -BEAT_TOLERANCE:
            j += 1

        else:
            i += 1

    matched = len(errors)

    return {
        "expected": len(expected),
        "predicted": len(predicted),
        "matched": matched,
        "precision": ratio(matched, len(predicted)),
        "recall": ratio(matched, len(expected)),
        "f1": ratio(
            2 * matched,
            len(expected) + len(predicted)
        ),
        "timing_error_sum": sum(errors),
        "mean_timing_error_ms": (
            sum(errors) / matched * 1000
            if matched else None
        )
    }


def evaluate_rhythm(reference, prediction, duration):
    expected_bpm = positive_number(reference.get("bpm"))
    predicted_bpm = positive_number(prediction.get("bpm"))

    absolute_error = None
    relative_error = None
    adjusted_error = None
    adjusted_relative_error = None
    adjusted_factor = None

    if expected_bpm is not None and predicted_bpm is not None:
        absolute_error = abs(
            expected_bpm - predicted_bpm
        )

        relative_error = (
            absolute_error / expected_bpm * 100
        )

        adjusted_factor = min(
            (0.5, 1.0, 2.0),
            key=lambda factor: abs(
                expected_bpm - predicted_bpm * factor
            )
        )

        adjusted_error = abs(
            expected_bpm
            - predicted_bpm * adjusted_factor
        )

        adjusted_relative_error = (
            adjusted_error / expected_bpm * 100
        )

    expected_beats = clean_beats(
        reference.get("beats"),
        duration
    )

    predicted_beats = clean_beats(
        prediction.get("beats"),
        duration
    )

    beats = None

    if expected_beats:
        beats = match_beats(
            expected_beats,
            predicted_beats
        )

    return {
        "reference_bpm": expected_bpm,
        "predicted_bpm": predicted_bpm,
        "absolute_bpm_error": absolute_error,
        "relative_bpm_error": relative_error,
        "adjusted_bpm_error": adjusted_error,
        "adjusted_relative_bpm_error": adjusted_relative_error,
        "adjusted_factor": adjusted_factor,
        "beat_tolerance_seconds": BEAT_TOLERANCE,
        "beats": beats
    }


def evaluate_reference(entry, kind, prediction, segments):
    reference, expected = load_reference(entry, kind)

    duration = float(reference["duration"])

    metrics, totals, confusion, classes, errors = (
        evaluate_harmony(
            expected,
            segments,
            duration
        )
    )

    transitions = evaluate_transitions(
        expected,
        segments
    )

    roots = evaluate_extended_roots(
        reference,
        segments,
        duration
    )

    metrics["extended_root_accuracy"] = roots["accuracy"]
    metrics["extended_root_coverage"] = roots["coverage"]

    metrics["no_chord_accuracy"] = metrics.pop(
        "silence_accuracy"
    )

    return {
        "reference_kind": kind,
        "reference_file": str(
            get_reference_path(entry, kind)
        ),
        "metrics": metrics,
        "totals": totals,
        "confusion_matrix": confusion,
        "class_metrics": classes,
        "transitions": transitions,
        "extended_roots": roots,
        "errors": errors
    }


def checkpoint_signature(entry, signature):
    digest = hashlib.sha256()

    digest.update(signature.encode())
    digest.update(entry["sha256"].encode())

    kinds = ["planned"]

    if entry["performance"] == "comp":
        kinds.append("performed")

    for kind in kinds:
        path = get_reference_path(entry, kind)

        digest.update(hash_file(path).encode())

    return digest.hexdigest()


def evaluate_recording(entry, analyzer, signature, reuse_v3=False):
    audio_path = DATASET_DIR / entry["audio"]

    if not audio_path.is_file():
        raise FileNotFoundError(str(audio_path))

    if hash_file(audio_path) != entry["sha256"]:
        raise ValueError("Audio hash mismatch.")

    started = time.perf_counter()

    if reuse_v3:
        prediction_path = BASE_DIR / "music_analysis" / f"{audio_path.stem}_{entry['sha256'][:12]}_v3.json"
        prediction = load_json(prediction_path)
        if str(prediction["analyzer"]["version"]) != "3.0" or prediction["source"]["sha256"] != entry["sha256"]:
            raise ValueError("Cached prediction version or source hash mismatch.")
    else:
        prediction, prediction_path = analyzer.analyze(audio_path)

    processing_time = time.perf_counter() - started

    duration = float(entry["duration"])

    predicted_duration = float(prediction["duration"])

    if not math.isfinite(predicted_duration):
        raise ValueError("Invalid prediction duration.")

    if abs(predicted_duration - duration) > 0.05:
        raise ValueError("Prediction duration mismatch.")

    segments = validate_segments(
        prediction["chords"],
        duration
    )

    if not segments:
        raise ValueError("Empty prediction.")

    version = str(
        prediction["analyzer"]["version"]
    )

    planned_reference, _ = load_reference(
        entry,
        "planned"
    )

    rhythm = evaluate_rhythm(
        planned_reference,
        prediction,
        duration
    )

    evaluations = {}

    if entry["performance"] == "comp":
        evaluations["comp_planned"] = evaluate_reference(
            entry,
            "planned",
            prediction,
            segments
        )

        evaluations["comp_performed"] = evaluate_reference(
            entry,
            "performed",
            prediction,
            segments
        )

    elif entry["performance"] == "solo":
        evaluations["solo_planned"] = evaluate_reference(
            entry,
            "planned",
            prediction,
            segments
        )

    else:
        raise ValueError("Unknown performance type.")

    return {
        "id": entry["id"],
        "player": entry["player"],
        "style": entry["style"],
        "performance": entry["performance"],
        "audio": entry["audio"],
        "sha256": entry["sha256"],
        "duration": duration,
        "analyzer_version": version,
        "benchmark_version": BENCHMARK_VERSION,
        "checkpoint_signature": checkpoint_signature(
            entry,
            signature
        ),
        "prediction_file": str(prediction_path),
        "prediction_sha256": hash_file(prediction_path),
        "prediction_reused": reuse_v3,
        "processing_time": processing_time,
        "rhythm": rhythm,
        "evaluations": evaluations
    }


def aggregate_harmony(records, category):
    selected = [
        (record, record["evaluations"][category])
        for record in records
        if category in record["evaluations"]
    ]

    totals = defaultdict(float)

    confusion = {
        expected: {
            predicted: 0.0
            for predicted in LABELS
        }
        for expected in LABELS
    }

    root_confusion = {
        expected: {
            predicted: 0.0
            for predicted in NOTES + ["N", "OTHER"]
        }
        for expected in NOTES
    }

    duration = 0.0

    expected_transitions = 0
    predicted_transitions = 0
    matched_transitions = 0
    transition_error_sum = 0.0
    temporal = defaultdict(float)

    root_evaluated = 0.0
    root_correct = 0.0
    root_rejected = 0.0

    zero_coverage = 0

    for record, result in selected:
        duration += record["duration"]

        for key, value in result["totals"].items():
            totals[key] += value

        if result["totals"].get("evaluated", 0) <= EPSILON:
            zero_coverage += 1

        for expected in LABELS:
            for predicted in LABELS:
                confusion[expected][predicted] += (
                    result["confusion_matrix"][expected][predicted]
                )

        transitions = result["transitions"]

        expected_transitions += transitions["expected"]
        predicted_transitions += transitions["predicted"]
        matched_transitions += transitions["matched"]

        mean_error = transitions["mean_timing_error_ms"]

        if mean_error is not None:
            transition_error_sum += (
                mean_error * transitions["matched"]
            )

        timing = transitions["temporal"]
        for key in ("expected", "predicted", "matched"):
            temporal[key] += timing[key]
        temporal["error_sum"] += (timing["mean_timing_error_ms"] or 0) * timing["matched"]

        roots = result["extended_roots"]

        root_evaluated += roots["evaluated_duration"]
        root_correct += roots["correct_duration"]
        root_rejected += roots["rejected_duration"]

        for expected in NOTES:
            for predicted in NOTES + ["N", "OTHER"]:
                root_confusion[expected][predicted] += (
                    roots["confusion_matrix"][expected][predicted]
                )

    class_metrics = []

    for chord in LABELS:
        expected = sum(confusion[chord].values())

        predicted = sum(
            confusion[label][chord]
            for label in LABELS
        )

        correct = confusion[chord][chord]

        if expected + predicted <= EPSILON:
            continue

        class_metrics.append({
            "chord": chord,
            "expected_duration": expected,
            "predicted_duration": predicted,
            "correct_duration": correct,
            "precision": ratio(correct, predicted),
            "recall": ratio(correct, expected),
            "f1": ratio(
                2 * correct,
                expected + predicted
            )
        })

    return {
        "category": category,
        "recordings": len(selected),
        "zero_coverage_recordings": zero_coverage,
        "duration": duration,
        "evaluated_duration": totals["evaluated"],
        "ignored_duration": totals["ignored"],
        "coverage": ratio(totals["evaluated"], duration),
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
        "extended_root_accuracy": ratio(
            root_correct,
            root_evaluated
        ),
        "extended_root_coverage": ratio(
            root_evaluated,
            duration
        ),
        "extended_root_false_rejection": ratio(
            root_rejected,
            root_evaluated
        ),
        "no_chord_accuracy": ratio(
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
        "transitions": {
            "temporal": {
                "expected": int(temporal["expected"]),
                "predicted": int(temporal["predicted"]),
                "matched": int(temporal["matched"]),
                "precision": ratio(temporal["matched"], temporal["predicted"]),
                "recall": ratio(temporal["matched"], temporal["expected"]),
                "f1": ratio(2 * temporal["matched"], temporal["expected"] + temporal["predicted"]),
                "mean_timing_error_ms": temporal["error_sum"] / temporal["matched"] if temporal["matched"] else None
            },
            "expected": expected_transitions,
            "predicted": predicted_transitions,
            "matched": matched_transitions,
            "precision": ratio(
                matched_transitions,
                predicted_transitions
            ),
            "recall": ratio(
                matched_transitions,
                expected_transitions
            ),
            "f1": ratio(
                2 * matched_transitions,
                expected_transitions + predicted_transitions
            ),
            "mean_timing_error_ms": (
                transition_error_sum / matched_transitions
                if matched_transitions else None
            )
        },
        "totals": dict(totals),
        "class_metrics": class_metrics,
        "confusion_matrix": confusion,
        "extended_root_confusion_matrix": root_confusion
    }


def mean(values):
    return sum(values) / len(values) if values else None


def aggregate_rhythm(records):
    rhythms = [
        record["rhythm"]
        for record in records
    ]

    tempo = [
        result
        for result in rhythms
        if result["absolute_bpm_error"] is not None
    ]

    tempo_reference_count = sum(result["reference_bpm"] is not None for result in rhythms)

    beat_results = [
        result["beats"]
        for result in rhythms
        if result["beats"] is not None
    ]

    expected = sum(
        result["expected"]
        for result in beat_results
    )

    predicted = sum(
        result["predicted"]
        for result in beat_results
    )

    matched = sum(
        result["matched"]
        for result in beat_results
    )

    timing_error = sum(
        result["timing_error_sum"]
        for result in beat_results
    )

    return {
        "recordings": len(records),
        "tempo_evaluated": len(tempo),
        "tempo_missing": tempo_reference_count - len(tempo),
        "tempo_reference_missing": len(records) - tempo_reference_count,
        "mean_absolute_bpm_error": mean([
            result["absolute_bpm_error"]
            for result in tempo
        ]),
        "mean_relative_bpm_error": mean([
            result["relative_bpm_error"]
            for result in tempo
        ]),
        "mean_adjusted_bpm_error": mean([
            result["adjusted_bpm_error"]
            for result in tempo
        ]),
        "tempo_accuracy_4_percent": ratio(
            sum(
                result["relative_bpm_error"] <= 4
                for result in tempo
            ),
            tempo_reference_count
        ),
        "adjusted_tempo_accuracy_4_percent": ratio(
            sum(
                result["adjusted_relative_bpm_error"] <= 4
                for result in tempo
            ),
            tempo_reference_count
        ),
        "beat_evaluated": len(beat_results),
        "beat_expected": expected,
        "beat_predicted": predicted,
        "beat_matched": matched,
        "beat_precision": ratio(matched, predicted),
        "beat_recall": ratio(matched, expected),
        "beat_f1": ratio(
            2 * matched,
            expected + predicted
        ),
        "mean_beat_error_ms": (
            timing_error / matched * 1000
            if matched else None
        )
    }


def aggregate_group(records):
    return {
        "recordings": len(records),
        "duration": sum(
            record["duration"]
            for record in records
        ),
        "processing_time": sum(
            record["processing_time"]
            for record in records
        ),
        "harmony": {
            category: aggregate_harmony(records, category)
            for category in CATEGORIES
        },
        "rhythm": aggregate_rhythm(records)
    }


def group_records(records, field):
    groups = defaultdict(list)

    for record in records:
        groups[record[field]].append(record)

    return {
        name: aggregate_group(group)
        for name, group in sorted(groups.items())
    }


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(rows)


def write_confusion(path, confusion, rows, columns):
    with path.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:
        writer = csv.writer(file)

        writer.writerow(
            ["EXPECTED/PREDICTED"] + columns
        )

        for expected in rows:
            writer.writerow(
                [expected] + [
                    round(
                        confusion[expected][predicted],
                        6
                    )
                    for predicted in columns
                ]
            )


def export_reports(records, failures, directory, args, signature):
    directory.mkdir(parents=True, exist_ok=True)

    global_results = aggregate_group(records)

    report = {
        "benchmark": "ARIA GuitarSet Benchmark",
        "benchmark_version": BENCHMARK_VERSION,
        "signature": signature,
        "split": args.split,
        "mode": "pilot" if args.pilot else "full",
        "primary_category": "comp_performed",
        "reference_limitations": [
            "Performed roots and boundaries derive from chord sheets.",
            "Solo recordings share accompaniment chord annotations.",
            "Unsupported chord qualities are excluded from chord accuracy.",
            "Extended root evaluation includes identifiable unsupported roots.",
            "Beat annotations represent the dataset rhythmic grid."
        ],
        "global": global_results,
        "by_style": group_records(records, "style"),
        "by_player": group_records(records, "player"),
        "by_performance": group_records(
            records,
            "performance"
        ),
        "failures": failures,
        "recordings": [
            record["id"]
            for record in records
        ]
    }

    save_json(
        directory / "benchmark.json",
        report
    )

    rows = []
    errors = []

    for record in records:
        for category, result in record["evaluations"].items():
            metrics = result["metrics"]

            rows.append({
                "id": record["id"],
                "player": record["player"],
                "style": record["style"],
                "performance": record["performance"],
                "category": category,
                "duration": record["duration"],
                "coverage": metrics["annotation_coverage"],
                "chord_accuracy": metrics["chord_accuracy"],
                "root_accuracy": metrics["root_accuracy"],
                "extended_root_accuracy": metrics[
                    "extended_root_accuracy"
                ],
                "extended_root_coverage": metrics[
                    "extended_root_coverage"
                ],
                "transition_f1": result["transitions"]["f1"],
                "temporal_f1": result["transitions"]["temporal"]["f1"],
                "false_rejection": metrics["false_rejection"],
                "reference_bpm": record["rhythm"]["reference_bpm"],
                "predicted_bpm": record["rhythm"]["predicted_bpm"],
                "processing_time": record["processing_time"]
            })

            for error in result["errors"]:
                errors.append({
                    "id": record["id"],
                    "category": category,
                    **error
                })

    write_csv(
        directory / "recordings.csv",
        rows,
        [
            "id",
            "player",
            "style",
            "performance",
            "category",
            "duration",
            "coverage",
            "chord_accuracy",
            "root_accuracy",
            "extended_root_accuracy",
            "extended_root_coverage",
            "transition_f1",
            "temporal_f1",
            "false_rejection",
            "reference_bpm",
            "predicted_bpm",
            "processing_time"
        ]
    )

    write_csv(
        directory / "errors.csv",
        errors,
        [
            "id",
            "category",
            "start",
            "end",
            "duration",
            "expected",
            "predicted"
        ]
    )

    for category, result in global_results["harmony"].items():
        category_dir = directory / category
        category_dir.mkdir(exist_ok=True)

        write_confusion(
            category_dir / "confusion_matrix.csv",
            result["confusion_matrix"],
            LABELS,
            LABELS
        )

        write_confusion(
            category_dir / "root_confusion_matrix.csv",
            result["extended_root_confusion_matrix"],
            NOTES,
            NOTES + ["N", "OTHER"]
        )

        write_csv(
            category_dir / "class_metrics.csv",
            result["class_metrics"],
            [
                "chord",
                "expected_duration",
                "predicted_duration",
                "correct_duration",
                "precision",
                "recall",
                "f1"
            ]
        )

    return report


def select_recordings(manifest, args):
    players = SPLITS[args.split]

    selected = sorted(
        [
            entry
            for entry in manifest
            if entry["player"] in players
        ],
        key=lambda entry: entry["id"]
    )

    if not args.pilot:
        return selected

    pilot = []

    styles = sorted({
        entry["style"]
        for entry in selected
    })

    for style in styles:
        candidates = [
            entry
            for entry in selected
            if entry["style"] == style
            and entry["performance"] == "comp"
        ]

        if not candidates:
            continue

        comp = candidates[0]

        solo_id = comp["id"][:-5] + "_solo"

        solo = next(
            (
                entry
                for entry in selected
                if entry["id"] == solo_id
            ),
            None
        )

        pilot.append(comp)

        if solo is not None:
            pilot.append(solo)

    return pilot


def print_recording(result, cached=False):
    status = "CACHED" if cached else "DONE"

    print(
        f"{status} | "
        f"{result['processing_time']:.2f}s | "
        f"ARIA {result['analyzer_version']}"
    )

    for category, evaluation in result["evaluations"].items():
        metrics = evaluation["metrics"]

        print(
            f"  {category:<18} "
            f"Chord: {percentage(metrics['chord_accuracy']):>8} "
            f"Root: {percentage(metrics['root_accuracy']):>8} "
            f"Extended root: {percentage(metrics['extended_root_accuracy']):>8} "
            f"Coverage: {percentage(metrics['annotation_coverage']):>8}"
        )


def print_summary(report):
    results = report["global"]

    separator()
    print("GUITARSET BENCHMARK RESULTS")
    separator()

    print(f"Recordings:      {results['recordings']}")
    print(f"Audio duration:  {results['duration']:.2f}s")
    print(f"Processing time: {results['processing_time']:.2f}s")
    print(f"Failures:        {len(report['failures'])}")

    for category, result in results["harmony"].items():
        separator()
        print(category.upper())
        separator()

        print(f"Recordings:          {result['recordings']}")
        print(f"Zero coverage:       {result['zero_coverage_recordings']}")
        print(f"Evaluated duration:  {result['evaluated_duration']:.2f}s")
        print(f"Coverage:            {percentage(result['coverage'])}")
        print(f"Chord accuracy:      {percentage(result['chord_accuracy'])}")
        print(f"Root accuracy:       {percentage(result['root_accuracy'])}")
        print(f"Extended root:       {percentage(result['extended_root_accuracy'])}")
        print(f"Root coverage:       {percentage(result['extended_root_coverage'])}")
        print(f"False rejection:     {percentage(result['false_rejection'])}")
        print(f"Transition F1:       {percentage(result['transitions']['f1'])}")
        print(f"Temporal F1:         {percentage(result['transitions']['temporal']['f1'])}")

    separator()
    print("RESULTS BY STYLE")
    separator()

    for style, group in report["by_style"].items():
        performed = group["harmony"]["comp_performed"]
        planned = group["harmony"]["comp_planned"]
        solo = group["harmony"]["solo_planned"]

        print(
            f"{style:<22} "
            f"Performed: {percentage(performed['chord_accuracy']):>8} "
            f"Planned: {percentage(planned['chord_accuracy']):>8} "
            f"Solo: {percentage(solo['chord_accuracy']):>8}"
        )

    separator()
    print("RHYTHM")
    separator()

    rhythm = results["rhythm"]

    print(f"Tempo evaluated: {rhythm['tempo_evaluated']}")

    for label, key in (
        ("Mean BPM error", "mean_absolute_bpm_error"),
        ("Adjusted BPM error", "mean_adjusted_bpm_error"),
        ("Mean beat error (ms)", "mean_beat_error_ms")
    ):
        value = rhythm[key]

        formatted = (
            f"{value:.2f}"
            if value is not None else "N/A"
        )

        print(f"{label:<25}{formatted}")

    print(
        "Tempo accuracy:          "
        + percentage(rhythm["tempo_accuracy_4_percent"])
    )

    print(
        "Adjusted tempo accuracy: "
        + percentage(rhythm["adjusted_tempo_accuracy_4_percent"])
    )

    print(
        "Beat F1:                 "
        + percentage(rhythm["beat_f1"])
    )

    separator()


def parse_arguments():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split",
        choices=list(SPLITS),
        default="development"
    )

    mode = parser.add_mutually_exclusive_group()

    mode.add_argument(
        "--pilot",
        action="store_true"
    )

    mode.add_argument(
        "--full",
        action="store_true"
    )

    parser.add_argument(
        "--force",
        action="store_true"
    )

    parser.add_argument(
        "--unlock-test",
        action="store_true"
    )

    parser.add_argument("--reuse-v3", action="store_true")

    args = parser.parse_args()

    if not args.full:
        args.pilot = True

    if args.split == "test" and not args.unlock_test:
        parser.error(
            "The test split is reserved. "
            "Use --unlock-test only after freezing ARIA."
        )

    return args


def main():
    args = parse_arguments()

    manifest = load_json(MANIFEST_PATH)

    selected = select_recordings(manifest, args)

    if not selected:
        raise ValueError("No recordings selected.")

    signature = get_signature() + ("_reuse_v3" if args.reuse_v3 else "")

    cache_dir = (
        REPORT_DIR
        / "checkpoints"
        / signature
    )

    cache_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    separator()
    print("ARIA - GUITARSET BENCHMARK 1.1")
    separator()

    print(f"Split:       {args.split}")
    print(f"Mode:        {'pilot' if args.pilot else 'full'}")
    print(f"Recordings:  {len(selected)}")
    print(f"Signature:   {signature}")
    print(f"Checkpoints: {cache_dir}")

    analyzer = None if args.reuse_v3 else ARIA(BASE_DIR)

    records = []
    failures = []
    interrupted = False

    started = time.perf_counter()

    try:
        for index, entry in enumerate(selected, 1):
            separator()

            print(
                f"[{index:03d}/{len(selected)}] "
                f"{entry['id']}",
                flush=True
            )

            checkpoint = (
                cache_dir / f"{entry['id']}.json"
            )

            try:
                expected_signature = checkpoint_signature(
                    entry,
                    signature
                )

                result = None
                cached = False

                if checkpoint.exists() and not args.force:
                    try:
                        candidate = load_json(checkpoint)

                        if (
                            candidate["checkpoint_signature"]
                            == expected_signature
                            and candidate["sha256"] == entry["sha256"]
                            and hash_file(Path(candidate["prediction_file"])) == candidate["prediction_sha256"]
                            and hash_file(
                                DATASET_DIR / entry["audio"]
                            ) == entry["sha256"]
                        ):
                            result = candidate
                            cached = True

                    except Exception:
                        result = None

                if result is None:
                    result = evaluate_recording(
                        entry,
                        analyzer,
                        signature,
                        reuse_v3=args.reuse_v3
                    )

                    save_json(
                        checkpoint,
                        result
                    )

                if (
                    records
                    and result["analyzer_version"]
                    != records[0]["analyzer_version"]
                ):
                    raise ValueError(
                        "Mixed analyzer versions."
                    )

                records.append(result)

                print_recording(
                    result,
                    cached
                )

            except Exception as error:
                failures.append({
                    "id": entry["id"],
                    "error": str(error)
                })

                print(f"ERROR: {error}")

    except KeyboardInterrupt:
        interrupted = True

        print()
        print("Interrupted. Completed checkpoints preserved.")

    if not records:
        save_json(
            cache_dir / "failures.json",
            failures
        )

        print("No successful evaluations.")
        return

    version = records[0]["analyzer_version"]

    directory = (
        REPORT_DIR
        / f"v{version}"
        / args.split
        / ("pilot" if args.pilot else "full")
        / signature
    )

    report = export_reports(
        records,
        failures,
        directory,
        args,
        signature
    )

    report["analyzer_version"] = version
    report["requested_recordings"] = len(selected)
    report["interrupted"] = interrupted

    report["complete"] = (
        not interrupted
        and not failures
        and len(records) == len(selected)
    )

    report["wall_time"] = (
        time.perf_counter() - started
    )

    save_json(
        directory / "benchmark.json",
        report
    )

    print_summary(report)

    print(f"Reports:   {directory}")
    print(f"Wall time: {report['wall_time']:.2f}s")
    print(
        "Status:    "
        + (
            "COMPLETE"
            if report["complete"]
            else "PARTIAL"
        )
    )

    separator()


if __name__ == "__main__":
    main()
