import argparse
import csv
import hashlib
import inspect
import json
import time

VERSION = "2.8"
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
CONFIGS["G13"] = {**CONFIGS["F02"], "representation": "peak_local"}
H_EXPERIMENTS = {}
for suffix, base in (("P", "G05"), ("L", "G08"), ("F", "G13")):
    for i in range(1, 9):
        H_EXPERIMENTS[f"H{i:02d}-{suffix}"] = {**CONFIGS[base], "temporal_strategy": i}
CONFIGS.update(H_EXPERIMENTS)


I_EXPERIMENTS = {}
for i, fraction in enumerate((.1,.2,.3,.4,.6,.7,.8,.9), 1):
    I_EXPERIMENTS[f"I{i:02d}"] = {"representation": "peak_local", "peak_fraction": fraction}
for i, mode in enumerate(("local_peaks", "peaks_local", "contrast_mix", "agreement_mix", "score_mix", "specialized", "regional_mix"), 9):
    I_EXPERIMENTS[f"I{i:02d}"] = {"representation": mode}
I_EXPERIMENTS = {name + suffix: {**CONFIGS["F02"], **changes, "temporal_strategy": strategy} for name, changes in I_EXPERIMENTS.items() for suffix, strategy in (("", 0), ("-R", 5))}
CONFIGS.update(I_EXPERIMENTS)

J_CHANGES = (
    {"bass_weight": .10, "harmonic_weight": .90},
    {"bass_weight": .25, "harmonic_weight": .75},
    {"bass_weight": .35, "harmonic_weight": .65},
    {"bass_weight": .50, "harmonic_weight": .50},
    {"root_preference": 0.0},
    {"root_preference": .50},
    {"inversion_weights": (1.0, .65, .80)},
    {"root_strategy": "soft", "root_mix": .30},
    {"root_strategy": "multiple", "root_mix": .30, "root_candidates": 3},
    {"root_strategy": "specialized", "root_mix": .30},
    {"root_strategy": "competitors", "root_mix": .20},
    {"root_strategy": "discriminative", "root_mix": .20},
    {"third_weight": 0.0},
    {"template_weights": (1.0, 1.0, .75)},
    {"outside_weight": .20},
    {"root_strategy": "functional", "root_mix": .30},
)
J_CONTROLS = ["A00", "G05", "H05-F", "I15-R", "I12-R", "I02"]
J_EXPERIMENTS = {f"J{i:02d}-{suffix}": {**CONFIGS[base], **changes} for suffix, base in (("O", "I15-R"), ("A", "I12-R"), ("T", "I02")) for i, changes in enumerate(J_CHANGES, 1)}
CONFIGS.update(J_EXPERIMENTS)

J2_CHANGES = []
for weight in (.275, .30, .325, .375, .40):
    J2_CHANGES.append({"bass_weight": weight, "harmonic_weight": 1-weight})
for weight in (.25, .30, .35):
    bass = {"bass_weight": weight, "harmonic_weight": 1-weight}
    J2_CHANGES.extend([
        {**bass, "inversion_weights": (1., .65, .80)},
        {**bass, "third_weight": 0.},
        {**bass, "inversion_weights": (1., .65, .80), "third_weight": 0.},
    ])
J2_CHANGES.append({"inversion_weights": (1., .65, .80), "third_weight": 0.})
for mix in (.10, .20, .40):
    J2_CHANGES.append({"root_strategy": "soft", "root_mix": mix})
for weight in (.25, .35):
    J2_CHANGES.append({"bass_weight": weight, "harmonic_weight": 1-weight, "root_strategy": "soft", "root_mix": .20})
J2_EXPERIMENTS = {f"J2-{i:02d}-{suffix}": {**CONFIGS[base], **changes} for suffix, base in (("O", "I15-R"), ("A", "I12-R"), ("T", "I02")) for i, changes in enumerate(J2_CHANGES, 1)}
CONFIGS.update(J2_EXPERIMENTS)
J2_CONTROLS = J_CONTROLS + [f"J{i:02d}-{suffix}" for suffix in ("O", "A", "T") for i in (2, 3, 7, 8, 13)]




K_BASES = {"O": "J2-20-O", "A": "J2-20-A", "T": "J2-18-T"}
K_CHANGES = [{"key_weight": w} for w in (.05,.10,.20,.25,.35)]
K_CHANGES += [{"local_seconds": w, "local_mix": m} for w,m in ((4,.5),(8,.5),(16,.5),(8,.25),(8,.75))]
K_CHANGES += [{"progression_weight": w} for w in (.05,.10,.20)]
K_CHANGES += [{"neighbor_mix": w} for w in (.10,.20,.35)]
K_CHANGES += [
    {"local_seconds":8,"local_mix":.5,"progression_weight":.10},
    {"local_seconds":4,"local_mix":.5,"progression_weight":.10},
    {"local_seconds":8,"local_mix":.5,"neighbor_mix":.20},
    {"local_seconds":8,"local_mix":.5,"progression_weight":.10,"neighbor_mix":.10},
    {"third_weight":0.,"local_seconds":8,"local_mix":.5},
    {"third_weight":0.,"progression_weight":.10},
    {"third_weight":0.,"local_seconds":8,"local_mix":.5,"progression_weight":.10},
    {"third_weight":0.,"local_seconds":8,"local_mix":.5,"progression_weight":.10,"neighbor_mix":.10},
]
K_EXPERIMENTS = {f"K{i:02d}-{line}": {**CONFIGS[base], **changes} for line,base in K_BASES.items() for i,changes in enumerate(K_CHANGES,1)}
CONFIGS.update(K_EXPERIMENTS)
K_CONTROLS = J2_CONTROLS + list(K_BASES.values()) + ["J2-13-O"]
assert len(K_EXPERIMENTS)==72 and len(set(K_CONTROLS))==25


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
    if mode in ("peak_local", "contrast_mix", "agreement_mix", "score_mix", "specialized", "regional_mix"):
        from copy import copy
        p, l = copy(analyzer), copy(analyzer)
        p.representation, l.representation = "peaks", "local"
        peaks = alternative_chroma(p, cqt, original)
        local = alternative_chroma(l, cqt, original)
        fraction = getattr(analyzer, "peak_fraction", 0.5)
        if mode == "contrast_mix":
            contrast = np.max(cqt, axis=0) / np.maximum(np.mean(cqt, axis=0), 1e-10)
            fraction = np.clip((contrast - 2) / 10, .15, .85)
        elif mode == "agreement_mix":
            ps = analyzer.chord_templates @ peaks
            ls = analyzer.chord_templates @ local
            pm = np.diff(np.sort(ps, axis=0)[-2:], axis=0)[0]
            lm = np.diff(np.sort(ls, axis=0)[-2:], axis=0)[0]
            fraction = np.clip((pm + .01)/(pm + lm + .02), .15, .85)
        elif mode == "specialized":
            return peaks
        elif mode == "regional_mix":
            peak_spectrum = spectral_representation(cqt, "peaks")
            local_spectrum = spectral_representation(cqt, "local")
            mixed = np.zeros_like(original)
            for octave in range(7):
                a = peak_spectrum[12*octave:12*(octave+1)] ** analyzer.spectral_compression
                b = local_spectrum[12*octave:12*(octave+1)] ** analyzer.spectral_compression
                a = librosa.util.normalize(a, norm=2, axis=0)
                b = librosa.util.normalize(b, norm=2, axis=0)
                fraction = .75 if octave in (2,3) else .25
                mixed += analyzer.octave_weights[octave] * (fraction*a+(1-fraction)*b)
            return librosa.util.normalize(median_filter(mixed, size=(1,5)), norm=2, axis=0)
        return librosa.util.normalize(fraction * peaks + (1-fraction) * local, norm=2, axis=0)
    if mode == "local_peaks":
        spectrum = spectral_representation(spectral_representation(cqt, "local"), "peaks")
    elif mode == "peaks_local":
        spectrum = spectral_representation(spectral_representation(cqt, "peaks"), "local")
    else:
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
    def contextual_emissions(self, emissions, scores, silence, chroma, boundaries, key, smooth=True):
        emissions = emissions.copy()
        if getattr(self, "local_mix", 0):
            radius = max(1, round(self.local_seconds * self.sample_rate / self.hop_length / 2))
            global_prior = self.get_key_prior(key)
            # Reuse local estimates on a half-second grid, including refinement calls.
            stride = max(1, round(.5 * self.sample_rate / self.hop_length))
            cache = {}
            for i,(a,b) in enumerate(zip(boundaries[:-1], boundaries[1:])):
                if silence[i]:
                    continue
                center = min(chroma.shape[1]-1, int((a+b)//2)//stride*stride)
                if center not in cache:
                    local = chroma[:,max(0,center-radius):min(chroma.shape[1],center+radius+1)]
                    cache[center] = self.get_key_prior(self.estimate_key(local))
                emissions[i,:-1] += self.local_mix * (cache[center]-global_prior)*self.emission_scale
        mix = getattr(self,"neighbor_mix",0) if smooth else 0
        if mix:
            original = scores[:,:-1].copy()
            for i in range(len(scores)):
                if silence[i]:
                    continue
                neighbors = [j for j in (i-1,i+1) if 0<=j<len(scores) and not silence[j]]
                if neighbors:
                    emissions[i,:-1] += mix*(original[neighbors].mean(axis=0)-original[i])*self.emission_scale
        return emissions

    def contextual_decode(self, emissions, scores, silence, key):
        weight = getattr(self,"progression_weight",0)
        if not weight:
            return self.viterbi_decode(emissions)
        transitions = self.build_transition_matrix()
        bonus = np.zeros_like(transitions)
        for a,notes_a in enumerate(self.chord_notes):
            for b,notes_b in enumerate(self.chord_notes):
                if a==b:
                    continue
                distance = (self.chord_roots[b]-self.chord_roots[a])%12
                shared = len(set(notes_a)&set(notes_b))
                bonus[a,b] = .35*(shared/2) + .40*(distance==5) + .25*(distance==5 and key["root"] is not None and self.chord_roots[b]==key["root"])
        dp = emissions[0].copy()
        back = np.zeros(emissions.shape,dtype=np.int32)
        for i in range(1,len(emissions)):
            ordered = np.sort(scores[i,:-1])
            ambiguity = np.clip(1-(ordered[-1]-ordered[-2])/.12,0,1)
            strength = 0 if silence[i] or silence[i-1] else weight*ambiguity*self.emission_scale
            candidates = dp[:,None]+transitions+strength*bonus
            back[i] = candidates.argmax(axis=0)
            dp = emissions[i]+candidates[back[i],np.arange(len(dp))]
        sequence = np.empty(len(emissions),dtype=np.int32)
        sequence[-1] = dp.argmax()
        for i in range(len(sequence)-1,0,-1):
            sequence[i-1] = back[i,sequence[i]]
        return sequence

    def calculate_bass_scores(self, bass):
        if not hasattr(self, "inversion_weights"):
            return super().calculate_bass_scores(bass)
        peak = float(np.max(bass))
        if peak < 1e-6:
            return np.full(len(self.chord_templates), .5)
        values = []
        for notes in self.chord_notes:
            relative = bass[notes] / peak
            compatibility = .65 * np.max(relative * self.inversion_weights) + .35 * np.sum(bass[notes])
            values.append((1-self.root_preference)*compatibility + self.root_preference*relative[0])
        return np.asarray(values)

    def calculate_emissions(self, chroma, bass_chroma, energy_db, boundaries, key):
        if not hasattr(self, "root_strategy"):
            return super().calculate_emissions(chroma, bass_chroma, energy_db, boundaries, key)
        emissions, scores, uncertainty, silence = super().calculate_emissions(chroma, bass_chroma, energy_db, boundaries, key)
        prior = self.get_key_prior(key)
        roots = self.chord_roots
        for i, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:])):
            if silence[i]:
                continue
            h = self.normalize_vector(np.mean(chroma[:, start:end], axis=1))
            b = np.mean(bass_chroma[:, start:end], axis=1)
            b = b / max(float(np.sum(b)), 1e-6)
            mass = h / max(float(np.sum(h)), 1e-6)
            base = scores[i, :-1].copy()
            grouped = base.reshape(12, 2)
            root_best = grouped.max(axis=1)
            root_mean = grouped.mean(axis=1)
            direct = h / max(float(h.max()), 1e-6)
            low = b / max(float(b.max()), 1e-6)
            fifth = np.roll(direct, -7)
            strategy = self.root_strategy
            if strategy == "soft":
                target = (.7*root_best + .3*root_mean)[roots]
            elif strategy == "multiple":
                evidence = .65*root_best + .25*direct + .10*low
                top = np.argsort(evidence, kind="stable")[-self.root_candidates:]
                target = evidence[roots] - .15*(~np.isin(roots, top))
            elif strategy == "specialized":
                target = (.55*direct + .25*low + .20*fifth)[roots]
            elif strategy == "competitors":
                target = base.copy()
                for j, notes in enumerate(self.chord_notes):
                    rivals = [k for k, other in enumerate(self.chord_notes) if roots[k] != roots[j] and len(set(notes)&set(other)) == 2]
                    if rivals:
                        rival = max(rivals, key=lambda k: base[k])
                        target[j] += .5*(mass[roots[j]]-mass[roots[rival]])
            elif strategy == "discriminative":
                target = base.copy()
                for j, notes in enumerate(self.chord_notes):
                    rivals = [k for k, other in enumerate(self.chord_notes) if roots[k] != roots[j] and len(set(notes)&set(other)) == 2]
                    if rivals:
                        rival = max(rivals, key=lambda k: base[k])
                        other = self.chord_notes[rival]
                        target[j] += sum(mass[n] for n in set(notes)-set(other)) - sum(mass[n] for n in set(other)-set(notes))
            elif strategy == "functional":
                root_evidence = .55*direct + .30*low + .15*fifth
                quality = np.array([.5 + .5*(direct[n[1]]-direct[(n[0]+(4 if self.chord_names[j].endswith("m") else 3))%12]) for j,n in enumerate(self.chord_notes)])
                target = .50*root_evidence[roots] + .20*quality + .30*self.calculate_harmonic_scores(h)
            else:
                raise ValueError(strategy)
            combined = np.clip((1-self.root_mix)*base + self.root_mix*target, 0, 1)
            ordered = np.sort(combined)
            uncertainty[i] = 1-np.clip((ordered[-1]-ordered[-2])/self.uncertainty_margin, 0, 1)
            unknown = np.clip(scores[i,-1] + ordered[-1]-base.max(), 0, 1)
            scores[i,:-1], scores[i,-1] = combined, unknown
            emissions[i,:-1] = (combined+prior)*self.emission_scale
            emissions[i,-1] = unknown*self.emission_scale
        return emissions, scores, uncertainty, silence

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
        if hasattr(self, "outside_weight"):
            scores -= self.outside_weight * np.asarray([max(0.0, 1.0-float(np.sum(mass[notes]))) for notes in self.chord_notes])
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
    if getattr(analyzer, "representation", "") in ("score_mix", "specialized"):
        from copy import copy
        p, l = copy(analyzer), copy(analyzer)
        p.representation, l.representation = "peaks", "local"
        return chroma, bass, energy, duration, alternative_chroma(p, cqt, chroma), alternative_chroma(l, cqt, chroma)
    return chroma, bass, energy, duration


def novelty_curve(chroma):
    from scipy.ndimage import uniform_filter1d
    smooth = uniform_filter1d(chroma, size=5, axis=1, mode="nearest")
    smooth = librosa.util.normalize(smooth, norm=2, axis=0)
    novelty = np.zeros(chroma.shape[1])
    if len(novelty) > 4:
        novelty[2:-2] = np.clip(1 - np.sum(smooth[:, :-4] * smooth[:, 4:], axis=0), 0, 1)
    return novelty


def adaptive_boundaries(analyzer, chroma, novelty, strategy, beat_frames):
    from scipy.signal import find_peaks
    n = chroma.shape[1]
    fps = analyzer.sample_rate / analyzer.hop_length
    minimum = max(2, round(0.12 * fps))
    maximum = max(minimum + 1, round(0.45 * fps))
    threshold = {1: 0.20, 2: 0.12, 3: 0.06, 4: 0.12}[strategy]
    peaks, _ = find_peaks(novelty, height=threshold, distance=minimum)
    candidates = set(map(int, peaks))
    if strategy == 4:
        candidates.update(int(x) for x in beat_frames if 0 < x < n and novelty[x] >= 0.04)
    selected = [0]
    for point in sorted(candidates):
        if point - selected[-1] >= minimum and n - point >= minimum:
            selected.append(point)
    selected.append(n)
    result = [0]
    for left, right in zip(selected[:-1], selected[1:]):
        pieces = max(1, int(np.ceil((right-left)/maximum)))
        result.extend(np.rint(np.linspace(left, right, pieces+1)[1:]).astype(int))
    return np.unique(result)


def adaptive_decode(analyzer, emissions, boundaries, novelty):
    if len(emissions) == 0:
        return np.array([], dtype=int)
    matrix = analyzer.build_transition_matrix()
    scores = emissions[0].copy()
    back = np.zeros(emissions.shape, dtype=int)
    for i in range(1, len(emissions)):
        point = min(int(boundaries[i]), len(novelty)-1)
        factor = 1.6 - 1.3 * min(1.0, novelty[point]/0.20)
        candidates = scores[:, None] + matrix * factor
        back[i] = np.argmax(candidates, axis=0)
        scores = candidates[back[i], np.arange(len(scores))] + emissions[i]
    sequence = np.zeros(len(emissions), dtype=int)
    sequence[-1] = np.argmax(scores)
    for i in range(len(sequence)-2, -1, -1):
        sequence[i] = back[i+1, sequence[i+1]]
    return sequence


def contextual_cleanup(sequence, boundaries, scores, fps):
    sequence = sequence.copy()
    original = sequence.copy()
    cuts = np.r_[0, np.flatnonzero(original[1:] != original[:-1])+1, len(original)]
    for left, right in zip(cuts[:-1], cuts[1:]):
        if left == 0 or right == len(original) or (boundaries[right]-boundaries[left])/fps >= 0.35:
            continue
        before, after = original[left-1], original[right]
        current = original[left]
        if current == scores.shape[1]-1 or before != after or before == scores.shape[1]-1:
            continue
        if np.mean(scores[left:right, current]-scores[left:right, before]) < 0.08:
            sequence[left:right] = before
    return sequence


def refine_boundaries(analyzer, sequence, boundaries, chroma, bass, energy, key, extra=()):
    if len(sequence) < 2:
        return boundaries
    fps = analyzer.sample_rate / analyzer.hop_length
    radius = max(1, round(0.15*fps))
    frame_bounds = np.arange(chroma.shape[1]+1)
    emissions, frame_scores, _, frame_silence = representation_emissions(analyzer, chroma, bass, energy, frame_bounds, key, extra)
    if getattr(analyzer, "local_mix", 0):
        emissions = analyzer.contextual_emissions(emissions, frame_scores, frame_silence, chroma, frame_bounds, key, smooth=False)
    result = boundaries.copy()
    for i in range(1, len(sequence)):
        if sequence[i-1] == sequence[i]:
            continue
        point = int(boundaries[i])
        low = max(int(result[i-1])+1, point-radius)
        high = min(int(boundaries[i+1])-1, point+radius)
        if high < low:
            continue
        candidates = np.arange(low, high+1)
        values = [emissions[low:p, sequence[i-1]].sum()+emissions[p:high, sequence[i]].sum() for p in candidates]
        result[i] = candidates[np.argmax(np.asarray(values)-0.02*np.abs(candidates-point))]
    return result


def representation_emissions(analyzer, chroma, bass, energy, boundaries, key, extra=()):
    if getattr(analyzer, "representation", "") == "score_mix":
        a = analyzer.calculate_emissions(extra[0], bass, energy, boundaries, key)
        b = analyzer.calculate_emissions(extra[1], bass, energy, boundaries, key)
        return (a[0]+b[0])*.5, (a[1]+b[1])*.5, (a[2]+b[2])*.5, a[3] & b[3]
    return analyzer.calculate_emissions(chroma, bass, energy, boundaries, key)


def predict(analyzer, data, beat_frames=()):
    chroma, bass, energy, duration = data[:4]
    extra = data[4:]
    duration = float(duration)
    key = analyzer.estimate_key(chroma)
    strategy = getattr(analyzer, "temporal_strategy", 0)
    boundaries = analyzer.build_boundaries(chroma.shape[1])
    novelty = novelty_curve(chroma) if strategy else None
    if strategy in (1, 2, 3, 4):
        boundaries = adaptive_boundaries(analyzer, chroma, novelty, strategy, beat_frames)
    emissions, scores, uncertainty, silence = representation_emissions(analyzer, chroma, bass, energy, boundaries, key, extra)
    if getattr(analyzer,"local_mix",0) or getattr(analyzer,"neighbor_mix",0):
        emissions = analyzer.contextual_emissions(emissions, scores, silence, chroma, boundaries, key)
    if strategy in (1, 2, 3, 4):
        emissions = emissions * (np.diff(boundaries) / max(1, round(analyzer.analysis_interval * analyzer.sample_rate / analyzer.hop_length)))[:, None]
    sequence = adaptive_decode(analyzer, emissions, boundaries, novelty) if strategy in (6, 8) else analyzer.contextual_decode(emissions, scores, silence, key)
    if strategy == 7:
        sequence = contextual_cleanup(sequence, boundaries, scores, analyzer.sample_rate/analyzer.hop_length)
    if strategy in (5, 8):
        refinement_chroma = extra[1] if getattr(analyzer, "representation", "") == "specialized" else chroma
        boundaries = refine_boundaries(analyzer, sequence, boundaries, refinement_chroma, bass, energy, key, extra)
        _, scores, uncertainty, silence = representation_emissions(analyzer, chroma, bass, energy, boundaries, key, extra)
    segments = analyzer.merge_segments(analyzer.build_segments(sequence, boundaries, scores, uncertainty, silence, bass, duration))
    return validate_segments(segments, duration), duration


def audio_beats(audio_path, analyzer):
    audio, sr = librosa.load(str(audio_path), sr=analyzer.sample_rate, mono=True)
    _, percussive = librosa.effects.hpss(audio)
    onset = librosa.onset.onset_strength(y=percussive, sr=sr, hop_length=analyzer.hop_length)
    _, beats = librosa.beat.beat_track(onset_envelope=onset, sr=sr, hop_length=analyzer.hop_length, trim=False)
    beats = np.asarray(beats, dtype=int)
    return np.unique(np.r_[beats, (beats[:-1]+beats[1:])//2])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--full', action='store_true')
    parser.add_argument('--configs', nargs='+', choices=list(CONFIGS), default=list(K_EXPERIMENTS))
    args = parser.parse_args()
    ids = list(dict.fromkeys(K_CONTROLS + args.configs))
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
        beat_frames = audio_beats(audio, ARIA(BASE)) if any(CONFIGS[name].get("temporal_strategy") == 4 for name in ids) else ()
        feature_sets = {}
        for name in ids:
            analyzer = ExperimentalARIA(BASE)
            for attr, value in CONFIGS[name].items():
                setattr(analyzer, attr, value)
            feature_key = (analyzer.spectral_compression, tuple(getattr(analyzer, "octave_weights", DEFAULT_OCTAVE_WEIGHTS)), getattr(analyzer, "representation", None), getattr(analyzer, "strength", None), getattr(analyzer, "mix", None), getattr(analyzer, "peak_fraction", None))
            if feature_key not in feature_sets:
                feature_sets[feature_key] = features(analyzer, raw)
            segments, duration = predict(analyzer, feature_sets[feature_key], beat_frames)
            if abs(duration - float(entry['duration'])) > .05:
                raise ValueError(f'Duration mismatch: {audio}')
            evaluation = evaluate_reference(entry, 'performed', {'chords': segments}, segments)
            records[name].append({'duration': duration, 'evaluations': {'comp_performed': evaluation}, 'segment_lengths': [x['end']-x['start'] for x in segments]})
        save_json(checkpoint, {"sha256": entry["sha256"], "records": {name: records[name][-1] for name in ids}})
        print(f'[{i}/{len(entries)}] {entry["id"]} | {len(ids)} configurations', flush=True)
    rows = []
    for name in ids:
        result = aggregate_harmony(records[name], 'comp_performed')
        rows.append({'experiment': name, 'parameters': CONFIGS[name], 'recordings': len(entries), 'coverage': result['coverage'], 'chord_accuracy': result['chord_accuracy'], 'root_accuracy': result['root_accuracy'], 'extended_root_accuracy': result['extended_root_accuracy'], 'transition_f1': result['transitions']['f1'], 'temporal_f1': result['transitions']['temporal']['f1']})
        lengths = [v for record in records[name] for v in record['segment_lengths']]
        rows[-1].update({'segment_count': len(lengths), 'median_segment_seconds': float(np.median(lengths)) if lengths else None, 'short_segment_percentage': 100*sum(v < .25 for v in lengths)/len(lengths) if lengths else None, 'predicted_transitions': result['transitions']['predicted'], 'mean_timing_error_ms': result['transitions']['mean_timing_error_ms'], 'transition_precision': result['transitions']['precision'], 'transition_recall': result['transitions']['recall'], 'temporal_precision': result['transitions']['temporal']['precision'], 'temporal_recall': result['transitions']['temporal']['recall']})
        totals = result['totals']
        harmonic = totals.get('harmonic', 0.0)
        correct = totals.get('correct_harmonic', 0.0)
        correct_root = totals.get('correct_root', 0.0)
        missing = sum(seconds for expected, predictions in result['confusion_matrix'].items() if expected not in ('N', 'U', 'OTHER') for predicted, seconds in predictions.items() if predicted in ('N', 'OTHER'))
        rows[-1].update({'quality_error_seconds': max(0.0, correct_root-correct), 'root_error_seconds': max(0.0, harmonic-correct_root-missing), 'missing_error_seconds': missing})
    baseline = rows[0]
    candidate = next(row for row in rows if row['experiment'] == 'G05')
    f02 = next(row for row in rows if row['experiment'] == 'H05-F')
    for row in rows:
        for metric in ('chord_accuracy','root_accuracy','extended_root_accuracy','transition_f1','temporal_f1'):
            row['delta_' + metric] = row[metric] - baseline[metric] if row[metric] is not None and baseline[metric] is not None else None
            row['delta_g05_' + metric] = row[metric] - candidate[metric] if row[metric] is not None and candidate[metric] is not None else None
            row['delta_h05f_' + metric] = row[metric] - f02[metric] if row[metric] is not None and f02[metric] is not None else None
    by_id = {row['experiment']: row for row in rows}
    for row in rows:
        base_id = {"O": "I15-R", "A": "I12-R", "T": "I02"}.get(row['experiment'].rsplit('-', 1)[-1]) if row['experiment'] in J_EXPERIMENTS or row['experiment'] in J2_EXPERIMENTS else None
        if row["experiment"] in K_EXPERIMENTS:
            base_id = K_BASES[row["experiment"].rsplit("-",1)[-1]]
        row['line_control'] = base_id
        for metric in ('chord_accuracy','root_accuracy','extended_root_accuracy','transition_f1','temporal_f1'):
            ref = by_id[base_id][metric] if base_id else None
            row['delta_line_' + metric] = row[metric] - ref if ref is not None and row[metric] is not None else None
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
