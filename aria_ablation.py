import argparse
import csv
import hashlib
import inspect
import json
import time

VERSION = "2.3"
from pathlib import Path

import librosa
import numpy as np
from scipy.ndimage import median_filter
from aria import ARIA
from evaluate_guitarset import DATASET_DIR, MANIFEST_PATH, load_json, hash_file, evaluate_reference, validate_segments, aggregate_harmony, save_json

BASE = Path(__file__).resolve().parent
CONFIGS = {
    'A00': {},
    'A01a': {'bass_weight': 0.0, 'harmonic_weight': 1.0},
    'A01b': {'bass_weight': 0.35, 'harmonic_weight': 0.65},
    'A01c': {'bass_weight': 0.5, 'harmonic_weight': 0.5},
    'A02a': {'root_preference': 0.0},
    'A02b': {'root_preference': 0.5},
    'A02c': {'root_preference': 0.85},
    'A06a': {'key_weight': 0.0},
    'A06b': {'key_weight': 0.06},
    'A07a': {'transition_penalty': 0.0},
    'A07b': {'transition_penalty': 1.3},
    'A07c': {'transition_penalty': 2.6},
    'A08a': {'analysis_interval': 0.05},
    'A08b': {'analysis_interval': 0.20},
}


GRID = {}
for i, interval in enumerate((0.10, 0.15, 0.20, 0.25, 0.30, 0.40)):
    for j, weight in enumerate((0.015, 0.03, 0.06, 0.09, 0.12)):
        name = {(0, 0): "A00", (0, 2): "A06b", (2, 0): "A08b"}.get((i, j), f"B{i*5+j:02d}")
        GRID[name] = CONFIGS[name] if name in CONFIGS else {"analysis_interval": interval, "key_weight": weight}
CONFIGS.update(GRID)
REFINEMENT = {"B24": CONFIGS["B24"]}
for i, (interval, weight) in enumerate(((0.25, 0.15), (0.25, 0.18), (0.25, 0.24), (0.30, 0.15), (0.30, 0.18), (0.30, 0.24), (0.35, 0.12), (0.35, 0.15), (0.35, 0.18), (0.35, 0.24)), 1):
    REFINEMENT[f"C{i:02d}"] = {"analysis_interval": interval, "key_weight": weight}
CONFIGS.update(REFINEMENT)

STRUCTURAL = {"C04": CONFIGS["C04"]}
for i, gamma in enumerate((0.20, 0.35, 0.50, 0.65, 0.90, 1.00, 1.20, 1.50), 1):
    STRUCTURAL[f"D{i:02d}"] = {**CONFIGS["C04"], "spectral_compression": gamma}
CONFIGS.update(STRUCTURAL)

DEFAULT_OCTAVE_WEIGHTS = (0.10, 0.45, 1.00, 1.00, 0.75, 0.30, 0.10)
OCTAVE_EXPERIMENTS = {}
for i, weights in enumerate((
    (1, 1, 1, 1, 1, 1, 1),
    (0.5, 1, 1, 0.65, 0.25, 0.1, 0),
    (0, 0.25, 1, 1, 0.25, 0, 0),
    (0, 0.1, 0.35, 0.65, 1, 1, 0.5),
    (0, 1, 1, 1, 0.5, 0, 0),
    (0, 0, 1, 1, 0, 0, 0),
    (0.1, 0.45, 1, 1, 0.25, 0.05, 0),
    (0, 0, 1, 1, 0.75, 0.3, 0.1),
    (0.25, 1, 0.85, 0.65, 0.4, 0.2, 0.1),
    (0.05, 0.75, 1, 1, 0.5, 0.15, 0.025),
), 1):
    OCTAVE_EXPERIMENTS[f"E{i:02d}"] = {**CONFIGS["D05"], "octave_weights": weights}
CONFIGS.update(OCTAVE_EXPERIMENTS)




F_EXPERIMENTS = {}
for i, changes in enumerate((
    {"third_weight": 0.0},
    {"third_weight": 0.075},
    {"third_weight": 0.30},
    {"third_weight": 0.45},
    {"template_weights": (1.5, 1.0, 1.0)},
    {"template_weights": (1.0, 1.5, 1.0)},
    {"template_weights": (1.0, 1.0, 0.5)},
    {"bass_weight": 0.0, "harmonic_weight": 1.0},
    {"bass_weight": 0.10, "harmonic_weight": 0.90},
    {"bass_weight": 0.25, "harmonic_weight": 0.75},
    {"bass_weight": 0.35, "harmonic_weight": 0.65},
    {"incompatible_weight": 0.10},
    {"incompatible_weight": 0.25},
    {"incompatible_weight": 0.50},
), 1):
    F_EXPERIMENTS[f"F{i:02d}"] = {**CONFIGS["E08"], **changes}
CONFIGS.update(F_EXPERIMENTS)


G_EXPERIMENTS = {}
for i, changes in enumerate((
    {"representation": "subtract", "strength": 0.15},
    {"representation": "subtract", "strength": 0.35},
    {"representation": "subtract", "strength": 0.65},
    {"representation": "adaptive_subtract", "strength": 0.50},
    {"representation": "peaks"},
    {"representation": "salience"},
    {"representation": "nmf"},
    {"representation": "local"},
    {"representation": "fusion", "mix": 0.25},
    {"representation": "fusion", "mix": 0.50},
    {"representation": "fusion", "mix": 0.75},
    {"representation": "adaptive_fusion"},
), 1):
    G_EXPERIMENTS[f"G{i:02d}"] = {**CONFIGS["F02"], **changes}
CONFIGS.update(G_EXPERIMENTS)


def harmonic_dictionary():
    dictionary = np.eye(84, dtype=np.float64)
    for h in range(2, 9):
        offset = 12 * np.log2(h)
        lower = int(np.floor(offset))
        fraction = offset - lower
        for shift, weight in ((lower, 1-fraction), (lower+1, fraction)):
            if shift < 84 and weight > 0:
                indices = np.arange(84-shift)
                dictionary[indices+shift, indices] += weight / h
    return dictionary


DICTIONARY = harmonic_dictionary()


def spectral_representation(cqt, mode, strength=0.0):
    x = np.asarray(cqt, dtype=np.float64)
    if mode in ("subtract", "adaptive_subtract"):
        interference = (DICTIONARY - np.eye(84)) @ x
        if mode == "adaptive_subtract":
            strength = strength * interference / (x + interference + 1e-10)
        return np.maximum(x - strength * interference, 0.0)
    if mode == "peaks":
        padded = np.pad(x, ((1,1),(0,0)))
        return x * ((x >= padded[:-2]) & (x >= padded[2:]))
    if mode in ("salience", "fusion", "adaptive_fusion"):
        residual = np.maximum(x - 0.35 * ((DICTIONARY - np.eye(84)) @ x), 0.0)
        support = (DICTIONARY.T @ x) / DICTIONARY.sum(axis=0)[:,None]
        return np.sqrt(residual * support)
    if mode == "nmf":
        target = DICTIONARY.T @ x
        gram = DICTIONARY.T @ DICTIONARY
        activation = np.maximum(x.copy(), 1e-10)
        for _ in range(40):
            activation *= target / (gram @ activation + 1e-10)
        return activation
    if mode == "local":
        from scipy.ndimage import uniform_filter1d
        local = uniform_filter1d(x, size=13, axis=0, mode="nearest")
        floor = np.maximum(x.max(axis=0, keepdims=True)*0.05, 1e-10)
        return x / np.sqrt(local + floor)
    raise ValueError(f"Unknown representation: {mode}")


def alternative_chroma(analyzer, cqt, original):
    mode = analyzer.representation
    spectrum = spectral_representation(cqt, mode, getattr(analyzer, "strength", 0.0))
    chroma = np.zeros_like(original)
    for index in range(84):
        chroma[index % 12] += spectrum[index] ** analyzer.spectral_compression * analyzer.octave_weights[index // 12]
    chroma = librosa.util.normalize(median_filter(chroma, size=(1,5)), norm=2, axis=0)
    if mode in ("fusion", "adaptive_fusion"):
        if mode == "adaptive_fusion":
            agreement = np.clip(np.sum(original * chroma, axis=0), 0, 1)
            mix = 0.25 + 0.50 * agreement
        else:
            mix = analyzer.mix
        chroma = librosa.util.normalize((1-mix)*original + mix*chroma, norm=2, axis=0)
    return chroma


class ExperimentalARIA(ARIA):
    def calculate_harmonic_scores(self, harmonic):
        if not any(hasattr(self, attr) for attr in ("third_weight", "template_weights", "incompatible_weight")):
            return super().calculate_harmonic_scores(harmonic)
        weights = np.asarray(getattr(self, "template_weights", (1.0, 1.0, 1.0)), dtype=np.float64)
        templates = self.chord_templates
        if hasattr(self, "template_weights"):
            templates = np.zeros_like(templates)
            for index, notes in enumerate(self.chord_notes):
                templates[index, notes] = weights / np.linalg.norm(weights)
        similarity = templates @ harmonic
        mass = np.abs(harmonic)
        mass /= max(float(np.sum(mass)), 0.000001)
        scores = np.zeros(len(templates), dtype=np.float64)
        for index, notes in enumerate(self.chord_notes):
            coverage = float(np.sum(mass[notes]))
            opposite = (notes[0] + (4 if self.chord_names[index].endswith("m") else 3)) % 12
            evidence = mass[notes[1]] - mass[opposite]
            incompatible = mass[opposite]
            scores[index] = similarity[index] * 0.75 + coverage * 0.25 + evidence * getattr(self, "third_weight", 0.15) - incompatible * getattr(self, "incompatible_weight", 0.0)
        return np.clip(scores, 0.0, 1.0)

def raw_features(analyzer, audio_path, cache):
    if cache.exists():
        with np.load(cache, allow_pickle=False) as data:
            return tuple(data[k].copy() for k in ("cqt", "energy", "duration"))
    audio, sr = librosa.load(str(audio_path), sr=analyzer.sample_rate, mono=True)
    energy = analyzer.extract_energy(audio)
    harmonic, _ = librosa.effects.hpss(audio)
    tuning = librosa.estimate_tuning(y=harmonic, sr=sr)
    if not np.isfinite(tuning):
        tuning = 0.0
    cqt = np.abs(librosa.cqt(y=harmonic, sr=sr, hop_length=analyzer.hop_length, fmin=librosa.note_to_hz("C1"), n_bins=84, bins_per_octave=12, tuning=tuning))
    duration = float(librosa.get_duration(y=audio, sr=sr))
    temp = cache.with_suffix(".tmp.npz")
    np.savez_compressed(temp, cqt=cqt, energy=energy, duration=duration)
    temp.replace(cache)
    return cqt, energy, duration


def features(analyzer, raw):
    cqt, energy, duration = raw
    chroma = np.zeros((12, cqt.shape[1]), dtype=np.float64)
    bass = np.zeros_like(chroma)
    weights = getattr(analyzer, "octave_weights", DEFAULT_OCTAVE_WEIGHTS)
    for index in range(84):
        magnitude = cqt[index]
        chroma[index % 12] += magnitude ** analyzer.spectral_compression * weights[index // 12]
        if index < 36:
            frequency = librosa.note_to_hz("C1") * 2 ** (index / 12)
            weight = 1.0 if frequency <= 130 else 0.45 if frequency <= 200 else 0.15
            bass[index % 12] += magnitude * weight
    chroma = librosa.util.normalize(median_filter(chroma, size=(1, 5)), norm=2, axis=0)
    bass = librosa.util.normalize(median_filter(bass, size=(1, 5)), norm=1, axis=0)
    if hasattr(analyzer, "representation"):
        chroma = alternative_chroma(analyzer, cqt, chroma)
    return chroma, bass, energy, duration


def predict(analyzer, data):
    chroma, bass, energy, duration = data
    duration = float(duration)
    key = analyzer.estimate_key(chroma)
    boundaries = analyzer.build_boundaries(chroma.shape[1])
    emissions, scores, uncertainty, silence = analyzer.calculate_emissions(chroma, bass, energy, boundaries, key)
    sequence = analyzer.viterbi_decode(emissions)
    segments = analyzer.merge_segments(analyzer.build_segments(sequence, boundaries, scores, uncertainty, silence, bass, duration))
    return validate_segments(segments, duration), duration


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--full', action='store_true')
    parser.add_argument('--configs', nargs='+', choices=list(CONFIGS), default=list(G_EXPERIMENTS))
    args = parser.parse_args()
    ids = list(dict.fromkeys(['A00', 'E08', 'F01', 'F02'] + args.configs))
    manifest = load_json(MANIFEST_PATH)
    entries = sorted((e for e in manifest if e['player'] in ['00','01','02','03'] and e['performance'] == 'comp'), key=lambda e: e['id'])
    if not args.full:
        selected = {}
        for e in entries:
            selected.setdefault((e['player'], e['style']), e)
        entries = list(selected.values())
    if not entries:
        raise ValueError('No development accompaniment recordings')
    signature = hashlib.sha256((hash_file(Path(inspect.getfile(ARIA))) + hash_file(Path(__file__)) + hash_file(MANIFEST_PATH) + hash_file(BASE / 'evaluate_guitarset.py') + hash_file(BASE / 'evaluate_aria_real.py') + librosa.__version__ + np.__version__).encode()).hexdigest()[:16]
    report_root = DATASET_DIR / 'ablation' / signature
    import scipy
    import soundfile
    legacy_signature = hashlib.sha256(("raw-cqt-v1" + hash_file(Path(inspect.getfile(ARIA))) + inspect.getsource(raw_features) + librosa.__version__ + np.__version__ + scipy.__version__ + soundfile.__version__).encode()).hexdigest()[:16]
    cache_dir = DATASET_DIR / "ablation" / "raw_features" / legacy_signature
    print("Feature cache:", cache_dir, flush=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    directory = report_root / ('full' if args.full else 'pilot') / hashlib.sha256(','.join(ids).encode()).hexdigest()[:12]
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = directory / 'checkpoints'
    checkpoint_dir.mkdir(exist_ok=True)
    records = {name: [] for name in ids}
    start = time.perf_counter()
    for i, entry in enumerate(entries, 1):
        audio = DATASET_DIR / entry['audio']
        if hash_file(audio) != entry['sha256']:
            raise ValueError(f'Audio hash mismatch: {audio}')
        checkpoint = checkpoint_dir / (entry['id'] + '.json')
        if checkpoint.exists():
            saved = load_json(checkpoint)
            if saved.get('sha256') == entry['sha256'] and set(saved.get('records', {})) == set(ids):
                for name in ids:
                    records[name].append(saved['records'][name])
                print(f'[{i}/{len(entries)}] {entry["id"]} | resumed', flush=True)
                continue
        raw = raw_features(ARIA(BASE), audio, cache_dir / (entry['sha256'] + '.npz'))
        feature_sets = {}
        for name in ids:
            analyzer = ExperimentalARIA(BASE)
            for attr, value in CONFIGS[name].items():
                setattr(analyzer, attr, value)
            feature_key = (analyzer.spectral_compression, tuple(getattr(analyzer, "octave_weights", DEFAULT_OCTAVE_WEIGHTS)), getattr(analyzer, "representation", None), getattr(analyzer, "strength", None), getattr(analyzer, "mix", None))
            if feature_key not in feature_sets:
                feature_sets[feature_key] = features(analyzer, raw)
            segments, duration = predict(analyzer, feature_sets[feature_key])
            if abs(duration - float(entry['duration'])) > .05:
                raise ValueError(f'Duration mismatch: {audio}')
            evaluation = evaluate_reference(entry, 'performed', {'chords': segments}, segments)
            records[name].append({'duration': duration, 'evaluations': {'comp_performed': evaluation}})
        save_json(checkpoint, {"sha256": entry["sha256"], "records": {name: records[name][-1] for name in ids}})
        print(f'[{i}/{len(entries)}] {entry["id"]} | {len(ids)} configurations', flush=True)
    rows = []
    for name in ids:
        result = aggregate_harmony(records[name], 'comp_performed')
        rows.append({'experiment': name, 'parameters': CONFIGS[name], 'recordings': len(entries), 'coverage': result['coverage'], 'chord_accuracy': result['chord_accuracy'], 'root_accuracy': result['root_accuracy'], 'extended_root_accuracy': result['extended_root_accuracy'], 'transition_f1': result['transitions']['f1'], 'temporal_f1': result['transitions']['temporal']['f1']})
        totals = result['totals']
        harmonic = totals.get('harmonic', 0.0)
        correct = totals.get('correct_harmonic', 0.0)
        correct_root = totals.get('correct_root', 0.0)
        missing = sum(seconds for expected, predictions in result['confusion_matrix'].items() if expected not in ('N', 'U', 'OTHER') for predicted, seconds in predictions.items() if predicted in ('N', 'OTHER'))
        rows[-1].update({'quality_error_seconds': max(0.0, correct_root-correct), 'root_error_seconds': max(0.0, harmonic-correct_root-missing), 'missing_error_seconds': missing})
    baseline = rows[0]
    candidate = next(row for row in rows if row['experiment'] == 'E08')
    f02 = next(row for row in rows if row['experiment'] == 'F02')
    for row in rows:
        for metric in ('chord_accuracy','root_accuracy','extended_root_accuracy','transition_f1','temporal_f1'):
            row['delta_' + metric] = row[metric] - baseline[metric] if row[metric] is not None and baseline[metric] is not None else None
            row['delta_e08_' + metric] = row[metric] - candidate[metric] if row[metric] is not None and candidate[metric] is not None else None
            row['delta_f02_' + metric] = row[metric] - f02[metric] if row[metric] is not None and f02[metric] is not None else None
    directory = report_root / ('full' if args.full else 'pilot') / hashlib.sha256(','.join(ids).encode()).hexdigest()[:12]
    directory.mkdir(parents=True, exist_ok=True)
    save_json(directory / 'ablation.json', {'version': VERSION, 'signature': signature, 'feature_cache_signature': legacy_signature, 'recordings': [e['id'] for e in entries], 'elapsed_seconds': time.perf_counter()-start, 'results': rows})
    with (directory / 'ablation.csv').open('w', newline='', encoding='utf-8-sig') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(rows, indent=2))
    print('Reports:', directory)


if __name__ == '__main__':
    main()
