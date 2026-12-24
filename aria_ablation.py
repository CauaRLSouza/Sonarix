import argparse
import csv
import hashlib
import inspect
import json
import time

VERSION = "1.1"
LEGACY_SCRIPT_HASH = "7933e53143c626c9a73083df8a80b6ad874a1d8dec0f0371a457bea8bacb51da"
from pathlib import Path

import librosa
import numpy as np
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

def features(analyzer, audio_path, cache):
    if cache.exists():
        with np.load(cache, allow_pickle=False) as data:
            return tuple(data[k].copy() for k in ('chroma', 'bass', 'energy', 'duration'))
    audio, sr = librosa.load(str(audio_path), sr=analyzer.sample_rate, mono=True)
    energy = analyzer.extract_energy(audio)
    harmonic, _ = librosa.effects.hpss(audio)
    chroma, bass, _ = analyzer.extract_harmonic_features(harmonic, sr)
    duration = float(librosa.get_duration(y=audio, sr=sr))
    temp = cache.with_suffix('.tmp.npz')
    np.savez_compressed(temp, chroma=chroma, bass=bass, energy=energy, duration=duration)
    temp.replace(cache)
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
    parser.add_argument('--configs', nargs='+', choices=list(CONFIGS), default=list(GRID))
    args = parser.parse_args()
    ids = list(dict.fromkeys(['A00'] + args.configs))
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
    root = DATASET_DIR / 'ablation' / signature
    legacy_signature = hashlib.sha256((hash_file(Path(inspect.getfile(ARIA))) + LEGACY_SCRIPT_HASH + hash_file(MANIFEST_PATH) + hash_file(BASE / "evaluate_guitarset.py") + hash_file(BASE / "evaluate_aria_real.py") + librosa.__version__ + np.__version__).encode()).hexdigest()[:16]
    cache_dir = DATASET_DIR / "ablation" / legacy_signature / "features"
    print("Feature cache:", cache_dir, flush=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    records = {name: [] for name in ids}
    start = time.perf_counter()
    for i, entry in enumerate(entries, 1):
        audio = DATASET_DIR / entry['audio']
        if hash_file(audio) != entry['sha256']:
            raise ValueError(f'Audio hash mismatch: {audio}')
        data = features(ARIA(BASE), audio, cache_dir / (entry['sha256'] + '.npz'))
        for name in ids:
            analyzer = ARIA(BASE)
            for attr, value in CONFIGS[name].items():
                setattr(analyzer, attr, value)
            segments, duration = predict(analyzer, data)
            if abs(duration - float(entry['duration'])) > .05:
                raise ValueError(f'Duration mismatch: {audio}')
            evaluation = evaluate_reference(entry, 'performed', {'chords': segments}, segments)
            records[name].append({'duration': duration, 'evaluations': {'comp_performed': evaluation}})
        print(f'[{i}/{len(entries)}] {entry["id"]} | {len(ids)} configurations', flush=True)
    rows = []
    for name in ids:
        result = aggregate_harmony(records[name], 'comp_performed')
        rows.append({'experiment': name, 'parameters': CONFIGS[name], 'recordings': len(entries), 'coverage': result['coverage'], 'chord_accuracy': result['chord_accuracy'], 'root_accuracy': result['root_accuracy'], 'extended_root_accuracy': result['extended_root_accuracy'], 'transition_f1': result['transitions']['f1'], 'temporal_f1': result['transitions']['temporal']['f1']})
    baseline = rows[0]
    for row in rows:
        for metric in ('chord_accuracy','root_accuracy','extended_root_accuracy','transition_f1','temporal_f1'):
            row['delta_' + metric] = row[metric] - baseline[metric] if row[metric] is not None and baseline[metric] is not None else None
    directory = root / ('full' if args.full else 'pilot') / hashlib.sha256(','.join(ids).encode()).hexdigest()[:12]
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
