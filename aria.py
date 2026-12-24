
import json
import hashlib
import librosa
import numpy as np

from pathlib import Path
from scipy.ndimage import median_filter


class ARIA:

    NOTES = [
        "C", "C#", "D", "D#", "E", "F",
        "F#", "G", "G#", "A", "A#", "B"
    ]

    CHORD_TYPES = {
        "": [0, 4, 7],
        "m": [0, 3, 7]
    }

    SUPPORTED_CHORDS = {
        "A", "B", "C", "D", "E", "F", "G"
    }

    MAJOR_PROFILE = np.array([
        6.35, 2.23, 3.48, 2.33,
        4.38, 4.09, 2.52, 5.19,
        2.39, 3.66, 2.29, 2.88
    ])

    MINOR_PROFILE = np.array([
        6.33, 2.68, 3.52, 5.38,
        2.60, 2.52, 5.19, 2.39,
        3.66, 3.34, 3.17, 3.34
    ])

    MINOR_PROFILE = np.array([
        6.33, 2.68, 3.52, 5.38,
        2.60, 3.53, 2.54, 4.75,
        3.98, 2.69, 3.34, 3.17
    ])

    def __init__(
        self,
        base_dir=None,
        sample_rate=22050,
        hop_length=512
    ):
        self.base_dir = (
            Path(base_dir)
            if base_dir
            else Path(__file__).resolve().parent
        )

        self.output_dir = (
            self.base_dir / "music_analysis"
        )

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        self.sample_rate = sample_rate
        self.hop_length = hop_length

        self.analysis_interval = 0.10
        self.spectral_compression = 0.80

        self.harmonic_weight = 0.82
        self.bass_weight = 0.18
        self.root_preference = 0.15

        self.key_weight = 0.015
        self.transition_penalty = 0.65
        self.emission_scale = 4.0

        self.silence_db = -48.0
        self.harmonic_threshold = 0.48
        self.uncertainty_margin = 0.035

        self.chord_names = []
        self.chord_templates = []
        self.chord_roots = []
        self.chord_notes = []

        self.build_chord_templates()

    def build_chord_templates(self):
        for root, note in enumerate(self.NOTES):
            for suffix, intervals in (
                self.CHORD_TYPES.items()
            ):
                indices = [
                    (root + interval) % 12
                    for interval in intervals
                ]

                template = np.zeros(
                    12,
                    dtype=np.float64
                )

                template[indices] = 1.0

                template /= np.linalg.norm(
                    template
                )

                self.chord_names.append(
                    note + suffix
                )

                self.chord_templates.append(
                    template
                )

                self.chord_roots.append(root)
                self.chord_notes.append(indices)

        self.chord_templates = np.asarray(
            self.chord_templates
        )

        self.chord_roots = np.asarray(
            self.chord_roots
        )

        self.chord_names.append("N")

    def get_audio_hash(self, audio_path):
        digest = hashlib.sha256()

        with audio_path.open("rb") as file:
            for chunk in iter(
                lambda: file.read(65536),
                b""
            ):
                digest.update(chunk)

        return digest.hexdigest()

    def normalize_vector(self, vector):
        norm = np.linalg.norm(vector)

        if norm < 0.000001:
            return np.zeros_like(vector)

        return vector / norm

    def estimate_key(self, chroma):
        profile = np.mean(
            chroma,
            axis=1
        )

        if np.std(profile) < 0.000001:
            return {
                "name": "Unknown",
                "root": None,
                "mode": None,
                "score": 0.0
            }

        candidates = []

        for root, note in enumerate(self.NOTES):
            for mode, base_profile in (
                ("major", self.MAJOR_PROFILE),
                ("minor", self.MINOR_PROFILE)
            ):
                rotated = np.roll(
                    base_profile,
                    root
                )

                score = np.corrcoef(
                    profile,
                    rotated
                )[0, 1]

                if not np.isfinite(score):
                    score = 0.0

                candidates.append({
                    "name": f"{note} {mode}",
                    "root": root,
                    "mode": mode,
                    "score": float(score)
                })

        best = max(
            candidates,
            key=lambda item: item["score"]
        )

        best["score"] = round(
            best["score"],
            4
        )

        return best

    def get_key_prior(self, key):
        prior = np.zeros(
            len(self.chord_templates),
            dtype=np.float64
        )

        if key["root"] is None:
            return prior

        root = key["root"]

        if key["mode"] == "major":
            degrees = [0, 2, 4, 5, 7, 9, 11]
        else:
            degrees = [0, 2, 3, 5, 7, 8, 10]

        scale = {
            (root + degree) % 12
            for degree in degrees
        }

        strength = np.clip(
            key["score"],
            0.0,
            1.0
        )

        for index, notes in enumerate(
            self.chord_notes
        ):
            contained = sum(
                note in scale
                for note in notes
            )

            prior[index] = (
                contained / 3
                * self.key_weight
                * strength
            )

        return prior

    def extract_harmonic_features(
        self,
        harmonic,
        sr
    ):
        tuning = librosa.estimate_tuning(
            y=harmonic,
            sr=sr
        )

        if not np.isfinite(tuning):
            tuning = 0.0

        cqt = np.abs(
            librosa.cqt(
                y=harmonic,
                sr=sr,
                hop_length=self.hop_length,
                fmin=librosa.note_to_hz("C1"),
                n_bins=84,
                bins_per_octave=12,
                tuning=tuning
            )
        )

        total_frames = cqt.shape[1]

        harmonic_chroma = np.zeros(
            (12, total_frames),
            dtype=np.float64
        )

        bass_chroma = np.zeros(
            (12, total_frames),
            dtype=np.float64
        )

        octave_weights = [
            0.10,
            0.45,
            1.00,
            1.00,
            0.75,
            0.30,
            0.10
        ]

        for index in range(84):
            pitch_class = index % 12
            octave = index // 12

            magnitude = cqt[index]

            harmonic_chroma[pitch_class] += (
                magnitude
                ** self.spectral_compression
                * octave_weights[octave]
            )

            if index < 36:
                frequency = (
                    librosa.note_to_hz("C1")
                    * 2 ** (index / 12)
                )

                if frequency <= 130:
                    weight = 1.0
                elif frequency <= 200:
                    weight = 0.45
                else:
                    weight = 0.15

                bass_chroma[pitch_class] += (
                    magnitude * weight
                )

        harmonic_chroma = median_filter(
            harmonic_chroma,
            size=(1, 5)
        )

        bass_chroma = median_filter(
            bass_chroma,
            size=(1, 5)
        )

        harmonic_chroma = librosa.util.normalize(
            harmonic_chroma,
            norm=2,
            axis=0
        )

        bass_chroma = librosa.util.normalize(
            bass_chroma,
            norm=1,
            axis=0
        )

        return (
            harmonic_chroma,
            bass_chroma,
            float(tuning)
        )

    def extract_energy(self, audio):
        energy = librosa.feature.rms(
            y=audio,
            frame_length=1024,
            hop_length=self.hop_length
        )[0]

        energy = np.asarray(
            energy,
            dtype=np.float64
        )

        peak = max(
            float(np.max(energy)),
            0.000001
        )

        energy_db = 20 * np.log10(
            np.maximum(
                energy / peak,
                0.00000001
            )
        )

        return energy_db

    def build_boundaries(self, total_frames):
        interval = max(
            1,
            round(
                self.analysis_interval
                * self.sample_rate
                / self.hop_length
            )
        )

        boundaries = np.arange(
            0,
            total_frames,
            interval,
            dtype=int
        )

        return np.unique(
            np.concatenate([
                boundaries,
                [total_frames]
            ])
        )

    def calculate_bass_scores(self, bass):
        scores = np.zeros(
            len(self.chord_templates),
            dtype=np.float64
        )

        peak = float(np.max(bass))

        if peak < 0.000001:
            scores.fill(0.5)
            return scores

        for index, notes in enumerate(
            self.chord_notes
        ):
            root = self.chord_roots[index]

            root_score = (
                bass[root] / peak
            )

            inversion_score = max(
                bass[note] / peak
                for note in notes
            )

            chord_mass = float(
                np.sum(bass[notes])
            )

            compatibility = (
                inversion_score * 0.65
                + chord_mass * 0.35
            )

            scores[index] = (
                compatibility
                * (1 - self.root_preference)
                + root_score
                * self.root_preference
            )

        return scores

    def calculate_harmonic_scores(
        self,
        harmonic
    ):
        similarity = (
            self.chord_templates @ harmonic
        )

        harmonic_mass = np.abs(harmonic)

        harmonic_mass /= max(
            float(np.sum(harmonic_mass)),
            0.000001
        )

        scores = np.zeros(
            len(self.chord_templates),
            dtype=np.float64
        )

        for index, notes in enumerate(
            self.chord_notes
        ):
            coverage = float(
                np.sum(harmonic_mass[notes])
            )

            third = notes[1]

            third_energy = (
                harmonic_mass[third]
            )

            opposite_third = (
                notes[0] + (
                    3
                    if self.chord_names[index].endswith("m")
                    is False
                    else 4
                )
            ) % 12

            opposite_energy = (
                harmonic_mass[opposite_third]
            )

            quality_evidence = (
                third_energy - opposite_energy
            )

            scores[index] = (
                similarity[index] * 0.75
                + coverage * 0.25
                + quality_evidence * 0.15
            )

        return np.clip(
            scores,
            0.0,
            1.0
        )

    def calculate_emissions(
        self,
        chroma,
        bass_chroma,
        energy_db,
        boundaries,
        key
    ):
        states = len(self.chord_names)

        steps = len(boundaries) - 1

        emissions = np.zeros(
            (steps, states),
            dtype=np.float64
        )

        acoustic_scores = np.zeros_like(
            emissions
        )

        uncertainty = np.zeros(
            steps,
            dtype=np.float64
        )

        silence_flags = np.zeros(
            steps,
            dtype=bool
        )

        key_prior = self.get_key_prior(key)

        for index, (start, end) in enumerate(
            zip(
                boundaries[:-1],
                boundaries[1:]
            )
        ):
            energy_slice = energy_db[
                start:min(end, len(energy_db))
            ]

            silence_ratio = (
                float(np.mean(
                    energy_slice < self.silence_db
                ))
                if len(energy_slice)
                else 1.0
            )

            if silence_ratio >= 0.75:
                emissions[index, :-1] = -20.0
                emissions[index, -1] = 0.0

                acoustic_scores[index, -1] = 1.0

                silence_flags[index] = True

                continue

            harmonic = np.mean(
                chroma[:, start:end],
                axis=1
            )

            harmonic = self.normalize_vector(
                harmonic
            )

            bass = np.mean(
                bass_chroma[:, start:end],
                axis=1
            )

            bass /= max(
                float(np.sum(bass)),
                0.000001
            )

            harmonic_scores = (
                self.calculate_harmonic_scores(
                    harmonic
                )
            )

            bass_scores = (
                self.calculate_bass_scores(
                    bass
                )
            )

            combined = (
                harmonic_scores
                * self.harmonic_weight
                + bass_scores
                * self.bass_weight
            )

            sorted_scores = np.sort(combined)

            best_score = float(
                sorted_scores[-1]
            )

            second_score = float(
                sorted_scores[-2]
            )

            margin = best_score - second_score

            uncertainty[index] = (
                1.0 - np.clip(
                    margin
                    / self.uncertainty_margin,
                    0.0,
                    1.0
                )
            )

            best_harmonic = float(
                np.max(harmonic_scores)
            )

            if best_harmonic < self.harmonic_threshold:
                unknown_score = (
                    best_score
                    + (
                        self.harmonic_threshold
                        - best_harmonic
                    ) * 0.60
                )

            else:
                unknown_score = (
                    best_score - 0.20
                )

            unknown_score = float(
                np.clip(
                    unknown_score,
                    0.0,
                    1.0
                )
            )

            acoustic_scores[index, :-1] = (
                combined
            )

            acoustic_scores[index, -1] = (
                unknown_score
            )

            emissions[index, :-1] = (
                combined + key_prior
            ) * self.emission_scale

            emissions[index, -1] = (
                unknown_score
                * self.emission_scale
            )

        return (
            emissions,
            acoustic_scores,
            uncertainty,
            silence_flags
        )

    def build_transition_matrix(self):
        states = len(self.chord_names)

        transitions = np.full(
            (states, states),
            -self.transition_penalty,
            dtype=np.float64
        )

        np.fill_diagonal(
            transitions,
            0.0
        )

        for previous in range(states - 1):
            for current in range(states - 1):
                if previous == current:
                    continue

                previous_notes = set(
                    self.chord_notes[previous]
                )

                current_notes = set(
                    self.chord_notes[current]
                )

                shared = len(
                    previous_notes
                    & current_notes
                )

                distance = (
                    self.chord_roots[current]
                    - self.chord_roots[previous]
                ) % 12

                penalty = (
                    self.transition_penalty
                )

                if distance in (5, 7):
                    penalty *= 0.90

                if distance == 0:
                    penalty *= 1.10

                if shared == 0:
                    penalty *= 1.10

                transitions[
                    previous,
                    current
                ] = -penalty

        transitions[-1, :-1] = -0.35
        transitions[:-1, -1] = -0.35
        transitions[-1, -1] = 0.0

        return transitions

    def viterbi_decode(self, emissions):
        steps, states = emissions.shape

        if steps == 0:
            return np.array(
                [],
                dtype=np.int32
            )

        transitions = (
            self.build_transition_matrix()
        )

        scores = np.full(
            (steps, states),
            -np.inf,
            dtype=np.float64
        )

        backtrack = np.zeros(
            (steps, states),
            dtype=np.int32
        )

        scores[0] = emissions[0]

        for step in range(1, steps):
            candidates = (
                scores[step - 1, :, None]
                + transitions
            )

            best_previous = np.argmax(
                candidates,
                axis=0
            )

            scores[step] = (
                candidates[
                    best_previous,
                    np.arange(states)
                ]
                + emissions[step]
            )

            backtrack[step] = best_previous

        sequence = np.zeros(
            steps,
            dtype=np.int32
        )

        sequence[-1] = int(
            np.argmax(scores[-1])
        )

        for step in range(
            steps - 2,
            -1,
            -1
        ):
            sequence[step] = backtrack[
                step + 1,
                sequence[step + 1]
            ]

        return sequence

    def estimate_inversion(
        self,
        state,
        bass_chroma,
        start,
        end
    ):
        if state >= len(self.chord_templates):
            return None, None

        bass = np.mean(
            bass_chroma[:, start:end],
            axis=1
        )

        if float(np.max(bass)) < 0.000001:
            return None, None

        notes = self.chord_notes[state]

        bass_note = int(
            np.argmax(bass)
        )

        if bass_note not in notes:
            return None, self.NOTES[bass_note]

        inversion = notes.index(
            bass_note
        )

        return inversion, self.NOTES[bass_note]

    def build_segments(
        self,
        sequence,
        boundaries,
        acoustic_scores,
        uncertainty,
        silence_flags,
        bass_chroma,
        duration
    ):
        segments = []

        for index, state in enumerate(sequence):
            chord = self.chord_names[state]

            start_frame = boundaries[index]
            end_frame = boundaries[index + 1]

            start = float(
                librosa.frames_to_time(
                    start_frame,
                    sr=self.sample_rate,
                    hop_length=self.hop_length
                )
            )

            end = float(
                librosa.frames_to_time(
                    end_frame,
                    sr=self.sample_rate,
                    hop_length=self.hop_length
                )
            )

            if index == len(sequence) - 1:
                end = duration

            start = min(start, duration)
            end = min(end, duration)

            if end <= start:
                continue

            inversion, bass_note = (
                self.estimate_inversion(
                    state,
                    bass_chroma,
                    start_frame,
                    end_frame
                )
            )

            score = float(
                acoustic_scores[index, state]
            )

            ambiguity = float(
                uncertainty[index]
            )

            reason = None

            if chord == "N":
                reason = (
                    "silence"
                    if silence_flags[index]
                    else "insufficient_harmonic_evidence"
                )

            segments.append({
                "start": round(start, 4),
                "end": round(end, 4),
                "chord": chord,
                "score": round(score, 4),
                "uncertainty": round(
                    ambiguity,
                    4
                ),
                "low_confidence": (
                    ambiguity >= 0.65
                    and chord != "N"
                ),
                "supported": (
                    chord in self.SUPPORTED_CHORDS
                ),
                "inversion": inversion,
                "bass_note": bass_note,
                "reason": reason
            })

        return segments

    def merge_segments(self, segments):
        merged = []

        for segment in segments:
            duration = (
                segment["end"]
                - segment["start"]
            )

            if (
                merged
                and merged[-1]["chord"]
                == segment["chord"]
                and merged[-1]["reason"]
                == segment["reason"]
            ):
                previous = merged[-1]

                previous_duration = (
                    previous["end"]
                    - previous["start"]
                )

                total_duration = (
                    previous_duration + duration
                )

                for field in (
                    "score",
                    "uncertainty"
                ):
                    previous[field] = round(
                        (
                            previous[field]
                            * previous_duration
                            + segment[field]
                            * duration
                        ) / max(
                            total_duration,
                            0.000001
                        ),
                        4
                    )

                previous["end"] = segment["end"]

                if segment["bass_note"] is not None:
                    note = segment["bass_note"]

                    previous["_bass_votes"][note] = (
                        previous["_bass_votes"].get(
                            note,
                            0.0
                        )
                        + duration
                    )

            else:
                item = segment.copy()

                item["_bass_votes"] = {}

                if item["bass_note"] is not None:
                    item["_bass_votes"][
                        item["bass_note"]
                    ] = duration

                merged.append(item)

        for segment in merged:
            segment["duration"] = round(
                segment["end"]
                - segment["start"],
                4
            )

            segment["low_confidence"] = (
                segment["uncertainty"] >= 0.65
                and segment["chord"] != "N"
            )

            votes = segment.pop(
                "_bass_votes"
            )

            if votes and segment["chord"] != "N":
                bass_note = max(
                    votes,
                    key=votes.get
                )

                segment["bass_note"] = bass_note

                chord_index = (
                    self.chord_names.index(
                        segment["chord"]
                    )
                )

                notes = self.chord_notes[
                    chord_index
                ]

                bass_index = self.NOTES.index(
                    bass_note
                )

                segment["inversion"] = (
                    notes.index(bass_index)
                    if bass_index in notes
                    else None
                )

        return merged

    def calculate_compatibility(
        self,
        segments
    ):
        supported_duration = 0.0
        unsupported_duration = 0.0
        unknown_duration = 0.0

        silence_duration = 0.0
        uncertain_duration = 0.0
        insufficient_duration = 0.0

        supported = set()
        unsupported = set()

        for segment in segments:
            chord = segment["chord"]
            duration = segment["duration"]

            if chord == "N":
                unknown_duration += duration

                if segment["reason"] == "silence":
                    silence_duration += duration
                else:
                    insufficient_duration += duration

            elif segment["supported"]:
                supported.add(chord)
                supported_duration += duration

            else:
                unsupported.add(chord)
                unsupported_duration += duration

            if segment["low_confidence"]:
                uncertain_duration += duration

        recognized_duration = (
            supported_duration
            + unsupported_duration
        )

        total_duration = (
            recognized_duration
            + unknown_duration
        )

        compatibility = (
            supported_duration
            / recognized_duration * 100
            if recognized_duration > 0
            else 0.0
        )

        coverage = (
            recognized_duration
            / total_duration * 100
            if total_duration > 0
            else 0.0
        )

        return {
            "percentage": round(
                compatibility,
                2
            ),
            "coverage": round(
                coverage,
                2
            ),
            "supported_chords": sorted(
                supported
            ),
            "unsupported_chords": sorted(
                unsupported
            ),
            "supported_duration": round(
                supported_duration,
                4
            ),
            "unsupported_duration": round(
                unsupported_duration,
                4
            ),
            "unknown_duration": round(
                unknown_duration,
                4
            ),
            "silence_duration": round(
                silence_duration,
                4
            ),
            "insufficient_evidence_duration": round(
                insufficient_duration,
                4
            ),
            "low_confidence_duration": round(
                uncertain_duration,
                4
            )
        }

    def calculate_chord_statistics(
        self,
        segments
    ):
        statistics = {}

        previous_chord = None

        for segment in segments:
            chord = segment["chord"]

            if chord not in statistics:
                statistics[chord] = {
                    "occurrences": 0,
                    "duration": 0.0
                }

            if chord != previous_chord:
                statistics[chord]["occurrences"] += 1

            statistics[chord]["duration"] += (
                segment["duration"]
            )

            previous_chord = chord

        total_duration = sum(
            item["duration"]
            for item in statistics.values()
        )

        result = []

        for chord, item in statistics.items():
            result.append({
                "chord": chord,
                "occurrences": item["occurrences"],
                "duration": round(
                    item["duration"],
                    4
                ),
                "percentage": round(
                    item["duration"]
                    / max(total_duration, 0.000001)
                    * 100,
                    2
                )
            })

        return sorted(
            result,
            key=lambda item: item["duration"],
            reverse=True
        )

    def analyze(
        self,
        audio_path,
        progress=None
    ):
        audio_path = Path(audio_path)

        if not audio_path.is_file():
            raise FileNotFoundError(
                str(audio_path)
            )

        def report(message):
            if progress:
                progress(message)

        report("Identificando arquivo...")

        audio_hash = self.get_audio_hash(
            audio_path
        )

        report("Carregando audio...")

        audio, sr = librosa.load(
            str(audio_path),
            sr=self.sample_rate,
            mono=True
        )

        if len(audio) == 0:
            raise ValueError("Audio vazio.")

        duration = float(
            librosa.get_duration(
                y=audio,
                sr=sr
            )
        )

        report("Analisando energia e silencio...")

        energy_db = self.extract_energy(
            audio
        )

        report(
            "Separando componentes harmonicos "
            "e percussivos..."
        )

        harmonic, percussive = (
            librosa.effects.hpss(audio)
        )

        report("Analisando ritmo e andamento...")

        onset = librosa.onset.onset_strength(
            y=percussive,
            sr=sr,
            hop_length=self.hop_length
        )

        tempo, beat_frames = (
            librosa.beat.beat_track(
                onset_envelope=onset,
                sr=sr,
                hop_length=self.hop_length,
                trim=False
            )
        )

        tempo_values = np.asarray(
            tempo
        ).reshape(-1)

        tempo = (
            float(tempo_values[0])
            if len(tempo_values)
            else 0.0
        )

        beat_times = librosa.frames_to_time(
            beat_frames,
            sr=sr,
            hop_length=self.hop_length
        )

        report(
            "Extraindo espectro harmonico "
            "e frequencias graves..."
        )

        chroma, bass_chroma, tuning = (
            self.extract_harmonic_features(
                harmonic,
                sr
            )
        )

        report("Estimando tonalidade...")

        key = self.estimate_key(chroma)

        report(
            "Construindo janelas temporais "
            "independentes..."
        )

        boundaries = self.build_boundaries(
            chroma.shape[1]
        )

        report(
            "Calculando evidencias harmonicas "
            "e inversoes..."
        )

        (
            emissions,
            acoustic_scores,
            uncertainty,
            silence_flags
        ) = self.calculate_emissions(
            chroma,
            bass_chroma,
            energy_db,
            boundaries,
            key
        )

        report(
            "Decodificando sequencia harmonica "
            "com Viterbi..."
        )

        sequence = self.viterbi_decode(
            emissions
        )

        report(
            "Construindo progressao harmonica..."
        )

        segments = self.build_segments(
            sequence,
            boundaries,
            acoustic_scores,
            uncertainty,
            silence_flags,
            bass_chroma,
            duration
        )

        segments = self.merge_segments(
            segments
        )

        report("Calculando estatisticas...")

        statistics = (
            self.calculate_chord_statistics(
                segments
            )
        )

        compatibility = (
            self.calculate_compatibility(
                segments
            )
        )

        result = {
            "schema_version": 1,
            "analyzer": {
                "name": "ARIA",
                "full_name": (
                    "Audio Recognition "
                    "and Intelligent Analysis"
                ),
                "version": "3.0"
            },
            "source": {
                "filename": audio_path.name,
                "sha256": audio_hash
            },
            "duration": round(duration, 4),
            "bpm": round(tempo, 2),
            "key": key,
            "tuning": round(tuning, 4),
            "time_signature": None,
            "beats": [
                round(float(t), 4)
                for t in beat_times
                if 0 <= t <= duration
            ],
            "chords": segments,
            "statistics": statistics,
            "compatibility": compatibility,
            "analysis_parameters": {
                "analysis_interval": (
                    self.analysis_interval
                ),
                "spectral_compression": (
                    self.spectral_compression
                ),
                "harmonic_weight": (
                    self.harmonic_weight
                ),
                "bass_weight": self.bass_weight,
                "root_preference": (
                    self.root_preference
                ),
                "key_weight": self.key_weight,
                "transition_penalty": (
                    self.transition_penalty
                ),
                "emission_scale": (
                    self.emission_scale
                ),
                "silence_db": self.silence_db,
                "harmonic_threshold": (
                    self.harmonic_threshold
                ),
                "uncertainty_margin": (
                    self.uncertainty_margin
                ),
                "chord_models": 24,
                "decoder": "Viterbi",
                "segmentation": "fixed_time"
            },
            "arrangement": {
                "parts": [],
                "strumming_patterns": []
            },
            "reviewed": False
        }

        report("Exportando analise...")

        output_path = (
            self.output_dir
            / (
                f"{audio_path.stem}"
                f"_{audio_hash[:12]}"
                f"_v3.json"
            )
        )

        with output_path.open(
            "w",
            encoding="utf-8"
        ) as file:
            json.dump(
                result,
                file,
                ensure_ascii=False,
                indent=4
            )

        report("Analise concluida.")

        return result, output_path
