import unittest

from convert_guitarset import reduce_chord

from evaluate_aria_real import (
    validate_segments,
    evaluate_harmony,
    evaluate_transitions
)

from evaluate_guitarset import (
    evaluate_extended_roots,
    evaluate_rhythm,
    match_beats,
    aggregate_harmony,
    aggregate_rhythm
)


def segment(start, end, chord):
    return {
        "start": start,
        "end": end,
        "chord": chord
    }


def evaluate(reference, prediction, duration):
    reference = validate_segments(
        reference,
        duration,
        reference=True
    )

    prediction = validate_segments(
        prediction,
        duration
    )

    return evaluate_harmony(
        reference,
        prediction,
        duration
    )


class TestHarmony(unittest.TestCase):

    def test_perfect_prediction(self):
        reference = [
            segment(0, 2, "C"),
            segment(2, 4, "G"),
            segment(4, 6, "Am")
        ]

        metrics, _, _, _, _ = evaluate(
            reference, reference, 6
        )

        self.assertAlmostEqual(
            metrics["chord_accuracy"], 100
        )

        self.assertAlmostEqual(
            metrics["root_accuracy"], 100
        )

    def test_completely_wrong_prediction(self):
        reference = [segment(0, 4, "C")]
        prediction = [segment(0, 4, "D")]

        metrics, _, _, _, _ = evaluate(
            reference, prediction, 4
        )

        self.assertAlmostEqual(
            metrics["chord_accuracy"], 0
        )

        self.assertAlmostEqual(
            metrics["root_accuracy"], 0
        )

    def test_correct_root_wrong_quality(self):
        reference = [segment(0, 4, "C")]
        prediction = [segment(0, 4, "Cm")]

        metrics, _, _, _, _ = evaluate(
            reference, prediction, 4
        )

        self.assertAlmostEqual(
            metrics["chord_accuracy"], 0
        )

        self.assertAlmostEqual(
            metrics["root_accuracy"], 100
        )

    def test_duration_weighting(self):
        reference = [
            segment(0, 9, "C"),
            segment(9, 10, "G")
        ]

        prediction = [segment(0, 10, "C")]

        metrics, _, _, _, _ = evaluate(
            reference, prediction, 10
        )

        self.assertAlmostEqual(
            metrics["chord_accuracy"], 90
        )

    def test_unreviewed_intervals(self):
        reference = [
            segment(0, 4, "C"),
            segment(4, 10, "U")
        ]

        prediction = [
            segment(0, 4, "C"),
            segment(4, 10, "D")
        ]

        metrics, totals, _, _, _ = evaluate(
            reference, prediction, 10
        )

        self.assertAlmostEqual(
            metrics["chord_accuracy"], 100
        )

        self.assertAlmostEqual(
            metrics["annotation_coverage"], 40
        )

        self.assertAlmostEqual(
            totals["ignored"], 6
        )

    def test_no_chord(self):
        reference = [segment(0, 4, "N")]

        metrics, _, _, _, _ = evaluate(
            reference, reference, 4
        )

        self.assertAlmostEqual(
            metrics["silence_accuracy"], 100
        )

        self.assertIsNone(
            metrics["chord_accuracy"]
        )

    def test_false_rejection(self):
        reference = [segment(0, 4, "C")]

        prediction = [
            segment(0, 3, "C"),
            segment(3, 4, "N")
        ]

        metrics, _, _, _, _ = evaluate(
            reference, prediction, 4
        )

        self.assertAlmostEqual(
            metrics["false_rejection"], 25
        )

    def test_false_detection(self):
        reference = [segment(0, 4, "N")]

        prediction = [
            segment(0, 3, "N"),
            segment(3, 4, "C")
        ]

        metrics, _, _, _, _ = evaluate(
            reference, prediction, 4
        )

        self.assertAlmostEqual(
            metrics["false_detection"], 25
        )

    def test_confusion_matrix_duration(self):
        reference = [segment(0, 10, "C")]

        prediction = [
            segment(0, 7, "C"),
            segment(7, 9, "Cm"),
            segment(9, 10, "G")
        ]

        _, _, confusion, _, _ = evaluate(
            reference, prediction, 10
        )

        self.assertAlmostEqual(
            confusion["C"]["C"], 7
        )

        self.assertAlmostEqual(
            confusion["C"]["Cm"], 2
        )

        self.assertAlmostEqual(
            confusion["C"]["G"], 1
        )

    def test_root_accuracy_invariant(self):
        reference = [
            segment(0, 3, "C"),
            segment(3, 6, "Am"),
            segment(6, 9, "G")
        ]

        prediction = [
            segment(0, 3, "C"),
            segment(3, 6, "A"),
            segment(6, 9, "F")
        ]

        metrics, _, _, _, _ = evaluate(
            reference, prediction, 9
        )

        self.assertAlmostEqual(
            metrics["chord_accuracy"], 100 / 3
        )

        self.assertAlmostEqual(
            metrics["root_accuracy"], 200 / 3
        )

        self.assertGreaterEqual(
            metrics["root_accuracy"],
            metrics["chord_accuracy"]
        )

    def test_class_f1_without_predictions(self):
        reference = [segment(0, 4, "C")]
        prediction = [segment(0, 4, "G")]

        _, _, _, classes, _ = evaluate(
            reference, prediction, 4
        )

        result = next(
            item for item in classes
            if item["chord"] == "C"
        )

        self.assertEqual(result["f1"], 0.0)

    def test_class_f1_without_reference(self):
        reference = [segment(0, 4, "C")]
        prediction = [segment(0, 4, "G")]

        _, _, _, classes, _ = evaluate(
            reference, prediction, 4
        )

        result = next(
            item for item in classes
            if item["chord"] == "G"
        )

        self.assertEqual(result["f1"], 0.0)

    def test_missing_prediction_is_not_no_chord(self):
        reference = [segment(0, 4, "N")]
        prediction = [segment(0, 2, "N")]

        metrics, _, _, _, _ = evaluate(
            reference, prediction, 4
        )

        self.assertAlmostEqual(
            metrics["overall_accuracy"], 50
        )


class TestExtendedRoots(unittest.TestCase):

    def test_different_denominators(self):
        reference = [
            segment(0, 2, "C"),
            segment(2, 10, "U")
        ]

        original = {
            "original_segments": [
                {
                    "start": 0,
                    "end": 2,
                    "original_chord": "C:maj"
                },
                {
                    "start": 2,
                    "end": 10,
                    "original_chord": "G:sus4"
                }
            ]
        }

        prediction = [segment(0, 10, "C")]

        metrics, _, _, _, _ = evaluate(
            reference, prediction, 10
        )

        extended = evaluate_extended_roots(
            original, prediction, 10
        )

        self.assertAlmostEqual(
            metrics["chord_accuracy"], 100
        )

        self.assertAlmostEqual(
            metrics["root_accuracy"], 100
        )

        self.assertAlmostEqual(
            extended["accuracy"], 20
        )

        self.assertAlmostEqual(
            extended["coverage"], 100
        )

    def test_enharmonic_root(self):
        reference = {
            "original_segments": [
                {
                    "start": 0,
                    "end": 4,
                    "original_chord": "Db:maj7"
                }
            ]
        }

        prediction = [segment(0, 4, "C#")]

        result = evaluate_extended_roots(
            reference, prediction, 4
        )

        self.assertAlmostEqual(
            result["accuracy"], 100
        )


class TestTransitions(unittest.TestCase):

    def setUp(self):
        self.reference = [
            segment(0, 2, "C"),
            segment(2, 4, "G")
        ]

    def test_perfect_transition(self):
        result = evaluate_transitions(
            self.reference,
            self.reference
        )

        self.assertAlmostEqual(
            result["f1"], 100
        )

    def test_inside_tolerance(self):
        prediction = [
            segment(0, 2.20, "C"),
            segment(2.20, 4, "G")
        ]

        result = evaluate_transitions(
            self.reference, prediction
        )

        self.assertAlmostEqual(
            result["f1"], 100
        )

    def test_outside_tolerance(self):
        prediction = [
            segment(0, 2.30, "C"),
            segment(2.30, 4, "G")
        ]

        result = evaluate_transitions(
            self.reference, prediction
        )

        self.assertAlmostEqual(
            result["f1"], 0
        )

    def test_correct_time_wrong_chord(self):
        prediction = [
            segment(0, 2, "C"),
            segment(2, 4, "F")
        ]

        result = evaluate_transitions(
            self.reference, prediction
        )

        self.assertAlmostEqual(
            result["f1"], 0
        )

    def test_extra_transitions(self):
        prediction = [
            segment(0, 1, "C"),
            segment(1, 1.5, "F"),
            segment(1.5, 2, "C"),
            segment(2, 4, "G")
        ]

        result = evaluate_transitions(
            self.reference, prediction
        )

        self.assertAlmostEqual(
            result["precision"], 100 / 3
        )

        self.assertAlmostEqual(
            result["recall"], 100
        )

        self.assertAlmostEqual(
            result["f1"], 50
        )

    def test_unreviewed_transition(self):
        reference = [
            segment(0, 2, "C"),
            segment(2, 4, "U"),
            segment(4, 6, "G")
        ]

        prediction = [
            segment(0, 3, "C"),
            segment(3, 6, "G")
        ]

        result = evaluate_transitions(
            reference, prediction
        )

        self.assertIsNone(
            result["f1"]
        )


class TestRhythm(unittest.TestCase):

    def test_perfect_beats(self):
        beats = [0.5, 1.0, 1.5, 2.0]

        result = match_beats(
            beats, beats
        )

        self.assertAlmostEqual(
            result["f1"], 100
        )

    def test_missing_beat(self):
        expected = [0.5, 1.0, 1.5, 2.0]
        predicted = [0.5, 1.0, 2.0]

        result = match_beats(
            expected, predicted
        )

        self.assertAlmostEqual(
            result["precision"], 100
        )

        self.assertAlmostEqual(
            result["recall"], 75
        )

        self.assertAlmostEqual(
            result["f1"], 600 / 7
        )

    def test_beat_tolerance(self):
        expected = [0.5, 1.0]
        predicted = [0.55, 1.10]

        result = match_beats(
            expected, predicted
        )

        self.assertEqual(
            result["matched"], 1
        )

        self.assertAlmostEqual(
            result["f1"], 50
        )

    def test_no_duplicate_matches(self):
        expected = [1.0]
        predicted = [0.98, 1.02]

        result = match_beats(
            expected, predicted
        )

        self.assertEqual(
            result["matched"], 1
        )

        self.assertAlmostEqual(
            result["precision"], 50
        )

    def test_octave_adjustment(self):
        reference = {
            "bpm": 120,
            "beats": []
        }

        prediction = {
            "bpm": 60,
            "beats": []
        }

        result = evaluate_rhythm(
            reference, prediction, 10
        )

        self.assertAlmostEqual(
            result["absolute_bpm_error"], 60
        )

        self.assertAlmostEqual(
            result["adjusted_bpm_error"], 0
        )

        self.assertAlmostEqual(
            result["adjusted_factor"], 2
        )


class TestChordConversion(unittest.TestCase):

    def test_major(self):
        self.assertEqual(
            reduce_chord("C:maj"), "C"
        )

    def test_minor(self):
        self.assertEqual(
            reduce_chord("A:min"), "Am"
        )

    def test_flat(self):
        self.assertEqual(
            reduce_chord("Bb:maj"), "A#"
        )

    def test_major_seventh(self):
        self.assertEqual(
            reduce_chord("C:maj7"), "C"
        )

    def test_minor_seventh(self):
        self.assertEqual(
            reduce_chord("A:min7"), "Am"
        )

    def test_dominant_seventh(self):
        self.assertEqual(
            reduce_chord("G:7"), "G"
        )

    def test_inversion(self):
        self.assertEqual(
            reduce_chord("C:maj/3"), "C"
        )

    def test_suspended(self):
        self.assertEqual(
            reduce_chord("C:sus4"), "U"
        )

    def test_diminished(self):
        self.assertEqual(
            reduce_chord("C:dim"), "U"
        )

    def test_removed_third(self):
        self.assertEqual(
            reduce_chord("C:maj(*3)"), "U"
        )

    def test_removed_fifth(self):
        self.assertEqual(
            reduce_chord("C:maj(*5)"), "C"
        )

    def test_altered_fifth(self):
        self.assertEqual(
            reduce_chord("C:maj(b5,*5)"), "U"
        )

    def test_explicit_major_intervals(self):
        self.assertEqual(
            reduce_chord("C:(1,3,5)"), "C"
        )

    def test_explicit_minor_intervals(self):
        self.assertEqual(
            reduce_chord("C:(1,b3,5)"), "Cm"
        )

    def test_no_chord(self):
        self.assertEqual(
            reduce_chord("N"), "N"
        )

    def test_unknown_chord(self):
        self.assertEqual(
            reduce_chord("X"), "U"
        )


class TestIntegrity(unittest.TestCase):

    def test_overlapping_segments(self):
        source = [
            segment(0, 3, "C"),
            segment(2, 4, "G")
        ]

        with self.assertRaises(ValueError):
            validate_segments(source, 4)

    def test_negative_duration(self):
        source = [
            segment(3, 2, "C")
        ]

        with self.assertRaises(ValueError):
            validate_segments(source, 4)

    def test_outside_audio(self):
        source = [
            segment(0, 5, "C")
        ]

        with self.assertRaises(ValueError):
            validate_segments(source, 4)

    def test_non_finite_timestamp(self):
        source = [
            segment(0, float("nan"), "C")
        ]

        with self.assertRaises(ValueError):
            validate_segments(source, 4)

    def test_adjacent_segments_merge(self):
        source = [
            segment(0, 2, "C"),
            segment(2, 4, "C")
        ]

        result = validate_segments(
            source, 4
        )

        self.assertEqual(
            result,
            [segment(0, 4, "C")]
        )


class TestAggregation(unittest.TestCase):

    def make_record(self, reference, prediction, duration):
        metrics, totals, confusion, classes, errors = evaluate(
            reference,
            prediction,
            duration
        )

        original = {
            "original_segments": [
                {
                    "start": item["start"],
                    "end": item["end"],
                    "original_chord": (
                        item["chord"][:-1] + ":min"
                        if item["chord"].endswith("m")
                        else item["chord"]
                    )
                }
                for item in reference
            ]
        }

        return {
            "duration": duration,
            "evaluations": {
                "comp_performed": {
                    "metrics": metrics,
                    "totals": totals,
                    "confusion_matrix": confusion,
                    "class_metrics": classes,
                    "errors": errors,
                    "transitions": evaluate_transitions(
                        reference,
                        prediction
                    ),
                    "extended_roots": evaluate_extended_roots(
                        original,
                        prediction,
                        duration
                    )
                }
            }
        }

    def test_weighted_recording_accuracy(self):
        first = self.make_record(
            [segment(0, 90, "C")],
            [segment(0, 90, "C")],
            90
        )

        second = self.make_record(
            [segment(0, 10, "G")],
            [segment(0, 10, "D")],
            10
        )

        result = aggregate_harmony(
            [first, second],
            "comp_performed"
        )

        self.assertAlmostEqual(
            result["chord_accuracy"], 90
        )

    def test_weighted_coverage(self):
        first = self.make_record(
            [segment(0, 90, "C")],
            [segment(0, 90, "C")],
            90
        )

        second = self.make_record(
            [
                segment(0, 5, "G"),
                segment(5, 10, "U")
            ],
            [segment(0, 10, "G")],
            10
        )

        result = aggregate_harmony(
            [first, second],
            "comp_performed"
        )

        self.assertAlmostEqual(
            result["coverage"], 95
        )

        self.assertAlmostEqual(
            result["evaluated_duration"], 95
        )

    def test_zero_coverage_recording(self):
        record = self.make_record(
            [segment(0, 10, "U")],
            [segment(0, 10, "C")],
            10
        )

        result = aggregate_harmony(
            [record],
            "comp_performed"
        )

        self.assertEqual(
            result["zero_coverage_recordings"], 1
        )

        self.assertIsNone(
            result["chord_accuracy"]
        )

        self.assertAlmostEqual(
            result["coverage"], 0
        )

    def test_empty_category(self):
        result = aggregate_harmony(
            [],
            "comp_performed"
        )

        self.assertEqual(
            result["recordings"], 0
        )

        self.assertIsNone(
            result["chord_accuracy"]
        )

        self.assertIsNone(
            result["coverage"]
        )

    def test_aggregated_confusion_matrix(self):
        first = self.make_record(
            [segment(0, 7, "C")],
            [segment(0, 7, "G")],
            7
        )

        second = self.make_record(
            [segment(0, 3, "C")],
            [segment(0, 3, "G")],
            3
        )

        result = aggregate_harmony(
            [first, second],
            "comp_performed"
        )

        self.assertAlmostEqual(
            result["confusion_matrix"]["C"]["G"],
            10
        )

    def test_aggregated_root_invariant(self):
        first = self.make_record(
            [segment(0, 8, "C")],
            [segment(0, 8, "Cm")],
            8
        )

        second = self.make_record(
            [segment(0, 2, "G")],
            [segment(0, 2, "G")],
            2
        )

        result = aggregate_harmony(
            [first, second],
            "comp_performed"
        )

        self.assertAlmostEqual(
            result["chord_accuracy"], 20
        )

        self.assertAlmostEqual(
            result["root_accuracy"], 100
        )

    def test_aggregated_transition_f1(self):
        reference = [
            segment(0, 2, "C"),
            segment(2, 4, "G")
        ]

        first = self.make_record(
            reference,
            reference,
            4
        )

        second = self.make_record(
            reference,
            [segment(0, 4, "C")],
            4
        )

        result = aggregate_harmony(
            [first, second],
            "comp_performed"
        )

        transitions = result["transitions"]

        self.assertEqual(
            transitions["expected"], 2
        )

        self.assertEqual(
            transitions["predicted"], 1
        )

        self.assertEqual(
            transitions["matched"], 1
        )

        self.assertAlmostEqual(
            transitions["f1"], 200 / 3
        )


class TestRhythmAggregation(unittest.TestCase):

    def make_record(
        self,
        reference_bpm,
        predicted_bpm,
        reference_beats=None,
        predicted_beats=None
    ):
        reference = {
            "bpm": reference_bpm,
            "beats": reference_beats or []
        }

        prediction = {
            "bpm": predicted_bpm,
            "beats": predicted_beats or []
        }

        return {
            "rhythm": evaluate_rhythm(
                reference,
                prediction,
                10
            )
        }

    def test_missing_bpm_counts_as_failure(self):
        first = self.make_record(
            120, 120
        )

        second = self.make_record(
            120, None
        )

        result = aggregate_rhythm(
            [first, second]
        )

        self.assertAlmostEqual(
            result["tempo_accuracy_4_percent"], 50
        )

    def test_missing_bpm_adjusted_accuracy(self):
        first = self.make_record(
            120, 60
        )

        second = self.make_record(
            120, None
        )

        result = aggregate_rhythm(
            [first, second]
        )

        self.assertAlmostEqual(
            result["adjusted_tempo_accuracy_4_percent"],
            50
        )

    def test_missing_reference_bpm_is_excluded(self):
        first = self.make_record(
            120, 120
        )

        second = self.make_record(
            None, 120
        )

        result = aggregate_rhythm(
            [first, second]
        )

        self.assertAlmostEqual(
            result["tempo_accuracy_4_percent"], 100
        )

    def test_all_predictions_missing(self):
        records = [
            self.make_record(120, None),
            self.make_record(100, None)
        ]

        result = aggregate_rhythm(
            records
        )

        self.assertAlmostEqual(
            result["tempo_accuracy_4_percent"], 0
        )

    def test_all_references_missing(self):
        records = [
            self.make_record(None, 120),
            self.make_record(None, 100)
        ]

        result = aggregate_rhythm(
            records
        )

        self.assertIsNone(
            result["tempo_accuracy_4_percent"]
        )

    def test_bpm_error_only_valid_predictions(self):
        first = self.make_record(
            120, 110
        )

        second = self.make_record(
            120, None
        )

        result = aggregate_rhythm(
            [first, second]
        )

        self.assertAlmostEqual(
            result["mean_absolute_bpm_error"], 10
        )

    def test_micro_averaged_beat_f1(self):
        first = self.make_record(
            120,
            120,
            [
                0.5, 1, 1.5, 2, 2.5,
                3, 3.5, 4, 4.5
            ],
            [
                0.5, 1, 1.5, 2, 2.5,
                3, 3.5, 4, 4.5
            ]
        )

        second = self.make_record(
            120,
            120,
            [0.5],
            []
        )

        result = aggregate_rhythm(
            [first, second]
        )

        self.assertAlmostEqual(
            result["beat_f1"], 1800 / 19
        )


class TestAdvancedTransitions(unittest.TestCase):

    def test_optimal_transition_matching(self):
        reference = [
            segment(0, 1.00, "C"),
            segment(1.00, 1.15, "G"),
            segment(1.15, 1.30, "C"),
            segment(1.30, 3.00, "G")
        ]

        prediction = [
            segment(0, 0.80, "C"),
            segment(0.80, 1.00, "G"),
            segment(1.00, 1.10, "C"),
            segment(1.10, 3.00, "G")
        ]

        result = evaluate_transitions(
            reference,
            prediction
        )

        self.assertEqual(
            result["matched"], 3
        )

        self.assertAlmostEqual(
            result["f1"], 100
        )

    def test_temporal_match_wrong_harmony(self):
        reference = [
            segment(0, 2, "C"),
            segment(2, 4, "G")
        ]

        prediction = [
            segment(0, 2, "Am"),
            segment(2, 4, "F")
        ]

        result = evaluate_transitions(
            reference,
            prediction
        )

        self.assertAlmostEqual(
            result["f1"], 0
        )

        self.assertIn(
            "temporal", result
        )

        self.assertAlmostEqual(
            result["temporal"]["f1"], 100
        )

    def test_temporal_match_outside_tolerance(self):
        reference = [
            segment(0, 2, "C"),
            segment(2, 4, "G")
        ]

        prediction = [
            segment(0, 2.5, "C"),
            segment(2.5, 4, "G")
        ]

        result = evaluate_transitions(
            reference,
            prediction
        )

        self.assertIn(
            "temporal", result
        )

        self.assertAlmostEqual(
            result["temporal"]["f1"], 0
        )

    def test_temporal_extra_transitions(self):
        reference = [
            segment(0, 2, "C"),
            segment(2, 4, "G")
        ]

        prediction = [
            segment(0, 1, "Am"),
            segment(1, 2, "Dm"),
            segment(2, 4, "F")
        ]

        result = evaluate_transitions(
            reference,
            prediction
        )

        self.assertIn(
            "temporal", result
        )

        self.assertAlmostEqual(
            result["temporal"]["precision"], 50
        )

        self.assertAlmostEqual(
            result["temporal"]["recall"], 100
        )

        self.assertAlmostEqual(
            result["temporal"]["f1"], 200 / 3
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)