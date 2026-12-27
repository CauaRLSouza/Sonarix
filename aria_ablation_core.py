import argparse
import csv
import hashlib
import inspect
import json
import time
import re
from collections import Counter, defaultdict

VERSION = "5.3-NG"
from pathlib import Path
from evaluate_guitarset import load_reference as load_guitarset_reference, original_root
from evaluate_aria_real import chord_root, EPSILON

import librosa
import numpy as np
from scipy.ndimage import median_filter
from aria import ARIA
from evaluate_guitarset import DATASET_DIR, MANIFEST_PATH, load_json, hash_file, evaluate_reference, validate_segments, aggregate_harmony, save_json

BASE = Path(__file__).resolve().parent
CONFIGS = {'L5-12-A': {'analysis_interval': 0.3,
             'bass_weight': 0.35,
             'harmonic_weight': 0.65,
             'key_weight': 0.05,
             'local_mix': 0.5,
             'local_seconds': 8,
             'neighbor_mix': 0.45,
             'nnls_bass': 1.0,
             'nnls_mix': 0.0,
             'octave_weights': [0, 0, 1, 1, 0.75, 0.3, 0.1],
             'progression_weight': 0.1,
             'representation': 'agreement_mix',
             'resolution': 48,
             'root_mix': 0.2,
             'root_strategy': 'soft',
             'spectral_compression': 0.9,
             'temporal_strategy': 5,
             'third_weight': 0.0,
             'tuned': True}}
DEFAULT_OCTAVE_WEIGHTS = (0.10,0.45,1.,1.,.75,.30,.10)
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


L6_CONDITION_KEYS = ("role_strength", "inversion_gate", "passing_gate", "pedal_gate", "stability_gate")


def column_normalize(matrix, norm=1):
    matrix = np.asarray(matrix, dtype=np.float64)
    denominator = np.linalg.norm(matrix, ord=norm, axis=0, keepdims=True)
    return np.divide(matrix, denominator, out=np.zeros_like(matrix), where=denominator > 1e-10)


def bass_context(analyzer, chroma, bass):
    from scipy.ndimage import uniform_filter1d
    h = column_normalize(uniform_filter1d(chroma, size=3, axis=1, mode="nearest"), 2)
    b = column_normalize(bass)
    n = b.shape[1]
    frames = np.arange(n)
    fps = analyzer.sample_rate / analyzer.hop_length
    present = (np.sum(b, axis=0) > 1e-8) & (np.linalg.norm(h, axis=0) > 1e-8)
    work = bass.copy()
    reduction = np.zeros(n, dtype=np.float64)

    def neighborhood(seconds):
        radius = max(1, round(seconds * fps))
        left, right = np.maximum(0, frames-radius), np.minimum(n-1, frames+radius)
        valid = (frames >= radius) & (frames+radius < n) & present & present[left] & present[right]
        return left, right, valid

    def cosine(a, c):
        return np.clip(np.sum(a*c, axis=0), 0., 1.)

    def overlap(a, c):
        return np.clip(np.sum(np.minimum(a,c), axis=0), 0., 1.)

    inversion = getattr(analyzer, "inversion_gate", 0.)
    passing = getattr(analyzer, "passing_gate", 0.)
    pedal = getattr(analyzer, "pedal_gate", 0.)
    stability = getattr(analyzer, "stability_gate", 0.)
    if inversion or passing:
        l, r, valid = neighborhood(.16)
        agreement = np.minimum(cosine(h[:,l],h), np.minimum(cosine(h,h[:,r]), cosine(h[:,l],h[:,r])))
        harmonic_stable = np.clip((agreement-.80)/.18, 0., 1.)
        changed = np.maximum(1-overlap(b,b[:,l]), 1-overlap(b,b[:,r]))
        if inversion:
            reduction += inversion * valid * harmonic_stable * np.clip((changed-.25)/.55,0.,1.)
        if passing:
            before_after = overlap(b[:,l],b[:,r])
            flank = .5*(b[:,l]+b[:,r])
            top = np.argmax(flank,axis=0)
            same = (np.argmax(b[:,l],axis=0)==np.argmax(b[:,r],axis=0))
            different = np.argmax(b,axis=0)!=top
            transient = np.clip((1-overlap(b,flank)-.25)/.60,0.,1.)
            gate = passing*valid*same*different*harmonic_stable*np.clip((before_after-.55)/.35,0.,1.)*transient
            work = (1-gate)*work + gate*flank
    if pedal:
        l, r, valid = neighborhood(.45)
        same = (np.argmax(b[:,l],axis=0)==np.argmax(b,axis=0)) & (np.argmax(b[:,r],axis=0)==np.argmax(b,axis=0))
        strength = np.minimum(np.max(b,axis=0),np.minimum(np.max(b[:,l],axis=0),np.max(b[:,r],axis=0)))
        persistent = np.minimum(overlap(b,b[:,l]),overlap(b,b[:,r]))
        change = 1.-cosine(h[:,l],h[:,r])
        reduction += pedal*valid*same*np.clip((strength-.30)/.45,0.,1.)*np.clip((persistent-.45)/.45,0.,1.)*np.clip((change-.13)/.42,0.,1.)
    if stability:
        width = max(3,2*round(.10*fps)+1)
        sustained = column_normalize(median_filter(b,size=(1,width)))
        agreement = overlap(b,sustained)
        valid = present & (np.sum(sustained,axis=0)>1e-8)
        gate = stability*valid*np.clip((1-agreement-.15)/.60,0.,1.)
        work = (1-gate)*work + gate*sustained
    return column_normalize(work), np.clip(reduction,0.,.65)


def role_adjustment(analyzer, harmonic, bass, base):
    strength = getattr(analyzer, "role_strength", 0.)
    if not strength or np.max(bass)<1e-8 or np.max(harmonic)<1e-8:
        return np.zeros_like(base)
    notes = np.asarray(analyzer.chord_notes,dtype=int)
    h = harmonic / np.max(harmonic)
    b = bass / np.max(bass)
    support = h[notes]
    other = np.sqrt(np.roll(support,1,axis=1)*np.roll(support,-1,axis=1))
    roles = b[notes]
    compatible = np.max(roles,axis=1)
    conditional = np.max(roles*(.40+.60*other),axis=1)
    delta = conditional-compatible
    plausible = base >= np.max(base)-.12
    delta -= float(np.mean(delta[plausible]))
    roots = base.reshape(12,2).max(axis=1)
    top = np.sort(roots)
    ambiguous = np.clip(1-(top[-1]-top[-2])/.16,0.,1.)
    return strength*analyzer.bass_weight*ambiguous*delta


class ExperimentalARIA(ARIA):
    def contextual_emissions(self, emissions, scores, silence, chroma, boundaries, key, smooth=True):
        emissions = emissions.copy()
        if getattr(self, "local_mix", 0):
            radius = max(1, round(self.local_seconds * self.sample_rate / self.hop_length / 2))
            global_prior = self.get_key_prior(key)

            stride = max(1, round(.5 * self.sample_rate / self.hop_length))
            cache = {}
            for i,(a,b) in enumerate(zip(boundaries[:-1], boundaries[1:])):
                if silence[i]:
                    continue
                center = min(chroma.shape[1]-1, int((a+b)//2)//stride*stride)
                if center not in cache:
                    local = chroma[:,max(0,center-radius):min(chroma.shape[1],center+radius+1)]
                    local_key = self.estimate_key(local)
                    cache[center] = (self.get_key_prior(local_key), local_key)
                local_prior, local_key = cache[center]
                if getattr(self,"adaptive_tonal",False):
                    g = np.clip(key["score"],0,1)
                    l = np.clip(local_key["score"],0,1)
                    local_mix = self.local_mix*l/(self.local_mix*l+(1-self.local_mix)*g+1e-12)
                    emissions[i,:-1] += ((1-local_mix)*g*global_prior+local_mix*l*local_prior-global_prior)*self.emission_scale
                else:
                    emissions[i,:-1] += self.local_mix * (local_prior-global_prior)*self.emission_scale
        mix = getattr(self,"neighbor_mix",0) if smooth else 0
        if mix:
            original = scores[:,:-1].copy()
            for i in range(len(scores)):
                if silence[i]:
                    continue
                neighbors = [j for j in (i-1,i+1) if 0<=j<len(scores) and not silence[j]]
                if neighbors:
                    threshold = getattr(self,"adaptive_neighbor",0)
                    if threshold:
                        weights = np.exp(-np.mean(np.abs(original[neighbors]-original[i]),axis=1)/threshold)
                        correction = (weights[:,None]*(original[neighbors]-original[i])).mean(axis=0)
                    else:
                        correction = original[neighbors].mean(axis=0)-original[i]
                    emissions[i,:-1] += mix*correction*self.emission_scale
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
        conditional = any(getattr(self, attr, 0.) for attr in L6_CONDITION_KEYS)
        reduction = None
        if conditional and any(getattr(self, attr, 0.) for attr in L6_CONDITION_KEYS[1:]):
            bass_chroma, reduction = bass_context(self,chroma,bass_chroma)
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
            initial = scores[i, :-1].copy()
            base = initial.copy()
            if conditional:
                if reduction is not None:
                    gate = float(np.mean(reduction[start:end]))
                    if gate and b.max()>1e-8:
                        base += gate*self.bass_weight*(self.calculate_harmonic_scores(h)-self.calculate_bass_scores(b))
                base = np.clip(base+role_adjustment(self,h,b,base),0.,1.)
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
            unknown = np.clip(scores[i,-1] + ordered[-1]-initial.max(), 0, 1)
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


def representation_emissions(analyzer, chroma, bass, energy, boundaries, key, extra=()):
    if getattr(analyzer,'score_fusion',False):
        e,s,u,z = analyzer.calculate_emissions(chroma,bass,energy,boundaries,key)
        ne,ns,nu,nz = analyzer.calculate_emissions(extra[0],bass,energy,boundaries,key)
        m = analyzer.nnls_mix
        if getattr(analyzer,'calibrate',False):
            a,b = s[:,:-1],ns[:,:-1]
            calibrated = (b-b.mean(axis=1,keepdims=True))*np.clip(a.std(axis=1,keepdims=True)/np.maximum(b.std(axis=1,keepdims=True),1e-6),.25,4.)+a.mean(axis=1,keepdims=True)
            calibrated = np.clip(calibrated,0,1)
            ne[:,:-1] += (calibrated-b)*analyzer.emission_scale
            ns[:,:-1] = calibrated
            ne[:,-1] = e[:,-1]
            ns[:,-1] = s[:,-1]
        valid = ~z
        e[valid] = (1-m)*e[valid]+m*ne[valid]
        s[valid] = (1-m)*s[valid]+m*ns[valid]
        ordered = np.sort(s[:,:-1],axis=1)
        u[valid] = 1-np.clip((ordered[valid,-1]-ordered[valid,-2])/analyzer.uncertainty_margin,0,1)
        return e,s,u,z
    if getattr(analyzer, "representation", "") == "score_mix":
        a = analyzer.calculate_emissions(extra[0], bass, energy, boundaries, key)
        b = analyzer.calculate_emissions(extra[1], bass, energy, boundaries, key)
        return (a[0]+b[0])*.5, (a[1]+b[1])*.5, (a[2]+b[2])*.5, a[3] & b[3]
    return analyzer.calculate_emissions(chroma, bass, energy, boundaries, key)


def nnls_activations(cqt, decay, whiten):
    from scipy.optimize import nnls
    x = np.maximum(np.asarray(cqt, dtype=np.float64), 0.)
    d = np.zeros((84, 49), dtype=np.float64)
    for j, fundamental in enumerate(range(16, 65)):
        for h in range(1, 9):
            pos = fundamental + 12 * np.log2(h)
            lo = int(pos)
            for k, w in ((lo, 1-(pos-lo)), (lo+1, pos-lo)):
                if k < 84:
                    d[k, j] += w / h**decay
    if whiten:
        from scipy.ndimage import uniform_filter1d
        scale = np.sqrt(np.maximum(uniform_filter1d(x.mean(axis=1), 13), max(x.max()*1e-4, 1e-10)))
        d = d / scale[:, None]
        x = x / scale[:, None]
    norms = np.maximum(np.linalg.norm(d, axis=0), 1e-12)
    d = d / norms
    a = np.zeros((84, x.shape[1]))
    for t in range(x.shape[1]):
        if x[:, t].max() > 1e-12:
            a[16:65, t] = nnls(d, x[:, t], maxiter=500)[0] / norms
    return a


def l2_features(analyzer, raw, activation_cache):
    data = features(analyzer, raw)
    if not hasattr(analyzer, "nnls_mix"):
        return data
    key = (getattr(analyzer, "nnls_decay", 1.), getattr(analyzer, "nnls_whiten", False))
    if key not in activation_cache:
        activation_cache[key] = nnls_activations(raw[0], *key)
    a = activation_cache[key]
    if getattr(analyzer, "nnls_stability", False):
        a = .5*a + .5*median_filter(a, size=(1, 5))
    chroma, bass, energy, duration = data[:4]
    notes = np.zeros_like(chroma)
    low = np.zeros_like(bass)
    for i in range(84):
        notes[i%12] += a[i] ** analyzer.spectral_compression
        if i < 36:
            f = librosa.note_to_hz("C1") * 2**(i/12)
            low[i%12] += a[i] * (1. if f <= 130 else .45 if f <= 200 else .15)
    notes = librosa.util.normalize(median_filter(notes, size=(1,5)), norm=2, axis=0)
    low = librosa.util.normalize(median_filter(low, size=(1,5)), norm=1, axis=0)
    m = analyzer.nnls_mix
    b = getattr(analyzer, "nnls_bass", 0.)
    return (librosa.util.normalize((1-m)*chroma+m*notes, norm=2, axis=0), librosa.util.normalize((1-b)*bass+b*low, norm=1, axis=0), energy, duration, *data[4:])


def high_spectrum(analyzer, audio_path, resolution, tuned, cache, harmonic_cache=None):
    if cache.exists():
        with np.load(cache, allow_pickle=False) as f:
            return f['spectrum'].copy()
    if harmonic_cache is not None and "high_audio" in harmonic_cache:
        harmonic, sr = harmonic_cache["high_audio"]
    else:
        audio, sr = librosa.load(str(audio_path), sr=analyzer.sample_rate, mono=True)
        harmonic, _ = librosa.effects.hpss(audio)
        if harmonic_cache is not None:
            harmonic_cache["high_audio"] = harmonic, sr
    tuning = librosa.estimate_tuning(y=harmonic, sr=sr, bins_per_octave=resolution) if tuned else 0.
    if not np.isfinite(tuning):
        tuning = 0.
    spectrum = np.abs(librosa.cqt(y=harmonic, sr=sr, hop_length=analyzer.hop_length, fmin=librosa.note_to_hz('C1'), n_bins=7*resolution, bins_per_octave=resolution, tuning=tuning))
    temp = cache.with_suffix('.tmp.npz')
    np.savez_compressed(temp, spectrum=spectrum)
    temp.replace(cache)
    return spectrum


def high_activations(spectrum, resolution, whiten, decay=1.):
    from scipy.optimize import nnls
    from scipy.ndimage import uniform_filter1d
    x = np.asarray(spectrum, dtype=np.float64)
    bins = np.arange(x.shape[0])
    d = np.zeros((len(bins),49))
    for j,n in enumerate(range(16,65)):
        for h in range(1,9):
            center = resolution*(n/12+np.log2(h))
            d[:,j] += np.exp(-.5*((bins-center)/.65)**2)/h**decay
    if whiten:
        scale = np.sqrt(np.maximum(uniform_filter1d(x.mean(axis=1), resolution+1), max(x.max()*1e-4,1e-10)))
        d /= scale[:,None]
        x = x / scale[:,None]
    norms = np.maximum(np.linalg.norm(d,axis=0),1e-12)
    d /= norms
    a = np.zeros((84,x.shape[1]))
    for t in range(x.shape[1]):
        if x[:,t].max()>1e-12:
            a[16:65,t] = nnls(d,x[:,t],maxiter=500)[0]/norms
    return a


def adaptive_bass_mix(original, separated):
    original_sorted = np.sort(original, axis=0)
    separated_sorted = np.sort(separated, axis=0)
    original_margin = original_sorted[-1] - original_sorted[-2]
    separated_margin = separated_sorted[-1] - separated_sorted[-2]
    fraction = np.clip(.75 + .75 * (separated_margin - original_margin), .50, 1.)
    original_present = np.sum(original, axis=0) > 1e-10
    separated_present = np.sum(separated, axis=0) > 1e-10
    fraction = np.where(~separated_present & original_present, 0., fraction)
    fraction = np.where(separated_present & ~original_present, 1., fraction)
    return librosa.util.normalize((1-fraction)*original + fraction*separated, norm=1, axis=0)


def high_cached_activations(analyzer, raw, activation_cache, audio, cache_dir, sha):
    resolution = analyzer.resolution
    tuned = getattr(analyzer, 'tuned', False)
    whiten = getattr(analyzer, 'nnls_whiten', False)
    decay = getattr(analyzer, 'nnls_decay', 1.)
    key = ('high', resolution, tuned, whiten, decay)
    if key in activation_cache:
        return activation_cache[key]
    import scipy
    cache_tag = hashlib.sha256(json.dumps({
        'algorithm': 'gaussian-nnls-v1',
        'resolution': resolution, 'tuned': tuned, 'whiten': whiten, 'decay': decay,
        'scipy': scipy.__version__, 'numpy': np.__version__, 'librosa': librosa.__version__,
    }, sort_keys=True).encode()).hexdigest()[:16]
    activation_dir = cache_dir / 'nnls'
    activation_dir.mkdir(exist_ok=True)
    path = activation_dir / f'{sha}-{cache_tag}.npz'
    if path.exists():
        with np.load(path, allow_pickle=False) as f:
            a = f['activations'].copy()
        if a.shape != (84, raw[0].shape[1]) or not np.all(np.isfinite(a)) or np.any(a < 0):
            raise ValueError(f'Invalid high-resolution activation cache: {path}')
    else:
        sk = ('spectrum', resolution, tuned)
        if sk not in activation_cache:
            activation_cache[sk] = high_spectrum(analyzer, audio, resolution, tuned, cache_dir / f'{sha}-{resolution}-{int(tuned)}.npz', activation_cache)
        a = high_activations(activation_cache[sk], resolution, whiten, decay)
        if a.shape != (84, raw[0].shape[1]) or not np.all(np.isfinite(a)) or np.any(a < 0):
            raise ValueError('Invalid high-resolution NNLS activations')
        temp = path.with_suffix('.tmp.npz')
        np.savez_compressed(temp, activations=a)
        temp.replace(path)
    activation_cache[key] = a
    return a


def l3_features(analyzer, raw, activation_cache, audio, cache_dir, sha):
    if not hasattr(analyzer,'resolution'):
        return l2_features(analyzer,raw,activation_cache)
    a = high_cached_activations(analyzer, raw, activation_cache, audio, cache_dir, sha)
    if a.shape[1] != raw[0].shape[1]:
        raise ValueError('High-resolution CQT frame count mismatch')
    chroma,bass,energy,duration = features(analyzer,raw)[:4]
    notes = np.zeros_like(chroma)
    low = np.zeros_like(bass)
    for i in range(84):
        notes[i%12] += a[i]**analyzer.spectral_compression
        if i<36:
            f = librosa.note_to_hz('C1')*2**(i/12)
            low[i%12] += a[i]*(1. if f<=130 else .45 if f<=200 else .15)
    notes = librosa.util.normalize(median_filter(notes,size=(1,5)),norm=2,axis=0)
    low = librosa.util.normalize(median_filter(low,size=(1,5)),norm=1,axis=0)
    m = analyzer.nnls_mix
    b = getattr(analyzer,'nnls_bass',0.)
    original_bass = bass
    if getattr(analyzer, 'adaptive_bass', False):
        bass = adaptive_bass_mix(original_bass, low)
    else:
        bass = librosa.util.normalize((1-b)*original_bass+b*low,norm=1,axis=0)
    if getattr(analyzer,'score_fusion',False):
        result = (chroma,bass,energy,duration,notes)
    else:
        result = (librosa.util.normalize((1-m)*chroma+m*notes,norm=2,axis=0),bass,energy,duration)
    if hasattr(analyzer, 'refinement_bass_mix'):
        fraction = analyzer.refinement_bass_mix
        refinement_bass = librosa.util.normalize((1-fraction)*original_bass+fraction*low,norm=1,axis=0)
        result += (refinement_bass,)
    return result


L6B_DEVELOPMENT_IDS = ['00_BN1-129-Eb_comp', '00_BN1-147-Gb_comp', '00_BN2-131-B_comp', '00_BN2-166-Ab_comp', '00_BN3-119-G_comp', '00_BN3-154-E_comp', '00_Funk1-114-Ab_comp', '00_Funk1-97-C_comp', '00_Funk2-108-Eb_comp', '00_Funk2-119-G_comp', '00_Funk3-112-C#_comp', '00_Funk3-98-A_comp', '00_Jazz1-130-D_comp', '00_Jazz1-200-B_comp', '00_Jazz2-110-Bb_comp', '00_Jazz2-187-F#_comp', '00_Jazz3-137-Eb_comp', '00_Jazz3-150-C_comp', '00_Rock1-130-A_comp', '00_Rock1-90-C#_comp', '00_Rock2-142-D_comp', '00_Rock2-85-F_comp', '00_Rock3-117-Bb_comp', '00_Rock3-148-C_comp', '00_SS1-100-C#_comp', '00_SS1-68-E_comp', '00_SS2-107-Ab_comp', '00_SS2-88-F_comp', '00_SS3-84-Bb_comp', '00_SS3-98-C_comp', '01_BN1-129-Eb_comp', '01_BN1-147-Gb_comp', '01_BN2-131-B_comp', '01_BN2-166-Ab_comp', '01_BN3-119-G_comp', '01_BN3-154-E_comp', '01_Funk1-114-Ab_comp', '01_Funk1-97-C_comp', '01_Funk2-108-Eb_comp', '01_Funk2-119-G_comp', '01_Funk3-112-C#_comp', '01_Funk3-98-A_comp', '01_Jazz1-130-D_comp', '01_Jazz1-200-B_comp', '01_Jazz2-110-Bb_comp', '01_Jazz2-187-F#_comp', '01_Jazz3-137-Eb_comp', '01_Jazz3-150-C_comp', '01_Rock1-130-A_comp', '01_Rock1-90-C#_comp', '01_Rock2-142-D_comp', '01_Rock2-85-F_comp', '01_Rock3-117-Bb_comp', '01_Rock3-148-C_comp', '01_SS1-100-C#_comp', '01_SS1-68-E_comp', '01_SS2-107-Ab_comp', '01_SS2-88-F_comp', '01_SS3-84-Bb_comp', '01_SS3-98-C_comp', '02_BN1-129-Eb_comp', '02_BN1-147-Gb_comp', '02_BN2-131-B_comp', '02_BN2-166-Ab_comp', '02_BN3-119-G_comp', '02_BN3-154-E_comp', '02_Funk1-114-Ab_comp', '02_Funk1-97-C_comp', '02_Funk2-108-Eb_comp', '02_Funk2-119-G_comp', '02_Funk3-112-C#_comp', '02_Funk3-98-A_comp', '02_Jazz1-130-D_comp', '02_Jazz1-200-B_comp', '02_Jazz2-110-Bb_comp', '02_Jazz2-187-F#_comp', '02_Jazz3-137-Eb_comp', '02_Jazz3-150-C_comp', '02_Rock1-130-A_comp', '02_Rock1-90-C#_comp', '02_Rock2-142-D_comp', '02_Rock2-85-F_comp', '02_Rock3-117-Bb_comp', '02_Rock3-148-C_comp', '02_SS1-100-C#_comp', '02_SS1-68-E_comp', '02_SS2-107-Ab_comp', '02_SS2-88-F_comp', '02_SS3-84-Bb_comp', '02_SS3-98-C_comp', '03_BN1-129-Eb_comp', '03_BN1-147-Gb_comp', '03_BN2-131-B_comp', '03_BN2-166-Ab_comp', '03_BN3-119-G_comp', '03_BN3-154-E_comp', '03_Funk1-114-Ab_comp', '03_Funk1-97-C_comp', '03_Funk2-108-Eb_comp', '03_Funk2-119-G_comp', '03_Funk3-112-C#_comp', '03_Funk3-98-A_comp', '03_Jazz1-130-D_comp', '03_Jazz1-200-B_comp', '03_Jazz2-110-Bb_comp', '03_Jazz2-187-F#_comp', '03_Jazz3-137-Eb_comp', '03_Jazz3-150-C_comp', '03_Rock1-130-A_comp', '03_Rock1-90-C#_comp', '03_Rock2-142-D_comp', '03_Rock2-85-F_comp', '03_Rock3-117-Bb_comp', '03_Rock3-148-C_comp', '03_SS1-100-C#_comp', '03_SS1-68-E_comp', '03_SS2-107-Ab_comp', '03_SS2-88-F_comp', '03_SS3-84-Bb_comp', '03_SS3-98-C_comp']
L6B_FROZEN = {"profiles": {'Bossa Nova': None, 'Funk': None, 'Jazz': None, 'Rock': None, 'Singer-Songwriter': None}}
L6B_METRICS = ('chord_accuracy', 'root_accuracy', 'extended_root_accuracy', 'transition_f1', 'temporal_f1')
def holdout_entries(manifest):
    by_id = {}
    for entry in manifest:
        if entry["id"] in by_id:
            raise ValueError(f'Duplicate recording ID: {entry["id"]}')
        by_id[entry["id"]] = entry
    styles = set(L6B_FROZEN["profiles"])
    development_ids = set(L6B_DEVELOPMENT_IDS)
    repertoire = {name[3:] for name in development_ids}
    expected = {player + "_" + suffix for player in ("04", "05") for suffix in repertoire}
    entries = sorted((e for e in manifest if e["player"] in ("04", "05") and e["performance"] == "comp"), key=lambda e: e["id"])
    if len(entries) != 60 or len(repertoire) != 30 or {e["id"] for e in entries} != expected:
        raise ValueError("L6-B requires exactly the 60 accompaniment recordings of players 04 and 05, matching the 30 GuitarSet arrangements of L6-A. Verify the manifest.")
    if not development_ids.issubset(by_id):
        raise ValueError("Manifest is missing development recordings; cannot verify the holdout split.")
    dev_hashes = {by_id[name]["sha256"] for name in development_ids}
    if len({e["sha256"] for e in entries}) != 60 or any(e["sha256"] in dev_hashes for e in entries):
        raise ValueError("Holdout contains duplicated audio or audio from the development split.")
    for player in ("04","05"):
        for style in styles:
            count = sum(e["player"] == player and e["style"] == style for e in entries)
            if count != 6:
                raise ValueError(f"Expected six holdout recordings for {player}/{style}, found {count}")
    for entry in entries:
        if not entry["id"].startswith(entry["player"] + "_"):
            raise ValueError("Recording ID and player do not agree.")
        for player in ("00","01","02","03"):
            known = by_id[player + "_" + entry["id"][3:]]
            if known["style"] != entry["style"] or known["player"] != player or known["performance"] != "comp":
                raise ValueError("Genre, player or performance metadata mismatch.")
    return entries


M1_METRICS = L6B_METRICS
M1_NOTES = tuple("C C# D D# E F F# G G# A A# B".split())
M1_CHORDS = tuple(n+s for n in M1_NOTES for s in ("","m"))


def safe_ratio(n,d):
    return 100.*n/d if d > EPSILON else None


def m1_entries(manifest):
    validation = holdout_entries(manifest)
    development = sorted((e for e in manifest if e["player"] in ("00","01","02","03") and e["performance"]=="comp"),key=lambda e:e["id"])
    if {e["id"] for e in development} != set(L6B_DEVELOPMENT_IDS) or len(development)!=120:
        raise ValueError("M1 requires the original 120 development and 60 former holdout accompaniment recordings.")
    entries = development+validation
    if len({e["sha256"] for e in entries})!=180:
        raise ValueError("Duplicated accompaniment audio.")
    return entries


def m1_boundaries(duration,*streams):
    return sorted({0.,duration}|{max(0.,min(duration,float(s[k]))) for stream in streams for s in stream for k in ("start","end")})


def stream_at(stream,times,default=None):
    result=[]
    i=0
    for t in times:
        while i<len(stream) and stream[i]["end"]<=t:
            i+=1
        result.append(stream[i] if i<len(stream) and stream[i]["start"]<=t<stream[i]["end"] else default)
    return result


def label_values(stream,times,default):
    return [s["chord"] if s is not None else default for s in stream_at(stream,times)]


def show(v):
    return "N/A" if v is None else f"{v:.4f}"


def m2_prepare_expert(analyzer,data):
    chroma,bass,energy,duration=data[:4]
    extra=data[4:]
    refinement_bass=bass
    if hasattr(analyzer,"refinement_bass_mix"):
        refinement_bass=extra[-1]
        extra=extra[:-1]
    if getattr(analyzer,"temporal_strategy",0)!=5:
        raise ValueError("Frozen M2 experts must use temporal strategy 5.")
    boundaries=analyzer.build_boundaries(chroma.shape[1])
    key=analyzer.estimate_key(chroma)
    emissions,scores,uncertainty,silence=representation_emissions(analyzer,chroma,bass,energy,boundaries,key,extra)
    if tuple(analyzer.chord_names)!=M1_CHORDS+("N",):
        raise ValueError("Analyzer chord vocabulary/order changed.")
    contextual=analyzer.contextual_emissions(emissions,scores,silence,chroma,boundaries,key) if getattr(analyzer,"local_mix",0) or getattr(analyzer,"neighbor_mix",0) else emissions.copy()
    sequence=analyzer.contextual_decode(contextual,scores,silence,key)
    frame_bounds=np.arange(chroma.shape[1]+1)
    refinement_chroma=extra[1] if getattr(analyzer,"representation","")=="specialized" else chroma
    frame_e,frame_s,_,frame_z=representation_emissions(analyzer,refinement_chroma,refinement_bass,energy,frame_bounds,key,extra)
    if getattr(analyzer,"local_mix",0):
        frame_e=analyzer.contextual_emissions(frame_e,frame_s,frame_z,refinement_chroma,frame_bounds,key,smooth=False)
    return {"analyzer":analyzer,"data":data,"duration":float(duration),"key":key,"boundaries":boundaries,"emissions":emissions,"scores":scores,"silence":silence,"uncertainty":uncertainty,"contextual":contextual,"sequence":sequence,"frame_emissions":frame_e}


def m2_refine(sequence,boundaries,frame_emissions,fps):
    if len(sequence)<2:
        return boundaries.copy()
    radius=max(1,round(.15*fps))
    result=boundaries.copy()
    for i in range(1,len(sequence)):
        if sequence[i-1]==sequence[i]:
            continue
        point=int(boundaries[i])
        low=max(int(result[i-1])+1,point-radius)
        high=min(int(boundaries[i+1])-1,point+radius)
        if high<low:
            continue
        candidates=np.arange(low,high+1)
        values=[frame_emissions[low:p,sequence[i-1]].sum()+frame_emissions[p:high,sequence[i]].sum() for p in candidates]
        result[i]=candidates[np.argmax(np.asarray(values)-.02*np.abs(candidates-point))]
    if np.any(np.diff(result)<=0):
        raise ValueError("Refinement produced non-increasing boundaries.")
    return result


def m2_labels(sequence,boundaries,expert):
    analyzer=expert["analyzer"]
    duration=expert["duration"]
    out=[]
    for i,state in enumerate(sequence):
        start=min(duration,float(librosa.frames_to_time(boundaries[i],sr=analyzer.sample_rate,hop_length=analyzer.hop_length)))
        end=duration if i==len(sequence)-1 else min(duration,float(librosa.frames_to_time(boundaries[i+1],sr=analyzer.sample_rate,hop_length=analyzer.hop_length)))
        start,end=round(start,4),round(end,4)
        if end>start:
            out.append({"start":start,"end":end,"chord":analyzer.chord_names[int(state)]})
    return validate_segments(out,duration)


def m2_control(expert):
    analyzer=expert["analyzer"]
    fps=analyzer.sample_rate/analyzer.hop_length
    bounds=m2_refine(expert["sequence"],expert["boundaries"],expert["frame_emissions"],fps)
    return m2_labels(expert["sequence"],bounds,expert)


CONTROL = "L5-12-A"
PARTITIONS = {"development_00_03": ("00","01","02","03"), "former_holdout_04_05": ("04","05")}
BASE_HISTORY = {"development_00_03": (79.05566687438044,82.0031892355273,78.8490062062687,48.37696335078534,62.72251308900524),
                "former_holdout_04_05": (68.52080691499445,72.11978862007157,66.4547639177799,38.91992551210428,56.98324022346368)}
ORACLE_HISTORY = {"development_00_03": (86.31464993285061,87.45788333118116,83.10039648258987,51.103482099068174,66.99362432564982),
                  "former_holdout_04_05": (75.5447,77.2704,71.1004,38.1192,58.6062)}
RECIPES = {
    "N-B": (CONTROL,"NB-CHROMA","NB-BASS","NB-BOTH","NB-SOFT","NB-PURSUIT"),
    "N-C": (CONTROL,"NC-SYNTH","NC-EMPIRICAL"),
    "N-E": ("NA-BOTH","NE-TRIAD","NE-EXPANDED"),
    "N-F": (CONTROL,"NF-01-DIRECT","NF-02-HIER","NF-03-TOP3","NF-04-MARGIN","NF-05-FALLBACK"),
    "N-G": (CONTROL,"NF-05-FALLBACK","NG-01-PERSIST","NG-02-DISCRIM","NG-03-OCTAVE","NG-04-CONSENSUS")
}
CRITICAL_IDS = {"02_Funk3-112-C#_comp","03_Jazz1-130-D_comp","03_Jazz1-200-B_comp","03_Jazz3-137-Eb_comp","03_Jazz3-150-C_comp","04_Funk1-114-Ab_comp","04_Funk1-97-C_comp","04_Funk2-108-Eb_comp","04_Funk2-119-G_comp","05_Jazz1-130-D_comp"}
PRIMARY = {"N-B":"NB-BOTH","N-C":"NC-EMPIRICAL","N-E":"NE-EXPANDED","N-F":"NF-05-FALLBACK","N-G":"NG-04-CONSENSUS"}
PITCH_MIN, PITCH_MAX = 40, 88
PITCH_THRESHOLD = .20
SYNTH = DICTIONARY[:,16:65].copy()
SYNTH /= np.maximum(SYNTH.sum(axis=0),1e-12)

def analyzer_instance():
    a=ExperimentalARIA(BASE)
    for key,value in CONFIGS[CONTROL].items():
        setattr(a,key,value)
    return a

def note_roll(path, frames, fps):
    doc=json.loads(path.read_text(encoding="utf-8-sig"))
    tracks=[a for a in doc["annotations"] if a["namespace"]=="note_midi"]
    if not tracks:
        raise ValueError(f"No note_midi tracks: {path}")
    roll=np.zeros((128,frames),dtype=np.float64)
    times=np.arange(frames)/fps
    count=0
    for track in tracks:
        for event in track["data"]:
            value,start=float(event["value"]),float(event["time"])
            end=start+float(event["duration"])
            if not np.isfinite([value,start,end]).all() or not 0<=value<=127 or end<start:
                raise ValueError(f"Invalid note event: {path}")
            if end<=start:
                continue
            left,right=np.searchsorted(times,[start,end],side="left")
            roll[int(round(value)),left:right]+=1.
            count+=1
    if not count or not roll.any():
        raise ValueError(f"Empty note reference: {path}")
    return roll,count

def norm_columns(x, norm=2):
    den=np.linalg.norm(x,ord=norm,axis=0)
    return x/np.maximum(den,1e-12)

def features_from_roll(roll, binary=False):
    chroma=np.zeros((12,roll.shape[1]))
    for pitch in range(len(roll)):
        chroma[pitch%12]+=roll[pitch]
    if binary:
        chroma=(chroma>0).astype(float)
    bass=np.zeros_like(chroma)
    active=(roll>0).any(axis=0)
    lowest=np.argmax(roll>0,axis=0)
    bass[lowest[active]%12,np.flatnonzero(active)]=1.
    return norm_columns(chroma),bass

def active_notes(activations, energy, silence_db):
    x=np.maximum(np.asarray(activations),0.)
    if x.shape[0]!=49:
        raise ValueError("Expected 49 guitar-pitch activations.")
    maximum=x.max(axis=0)
    valid=np.isfinite(maximum)&(maximum>1e-12)
    energy=np.asarray(energy).reshape(-1)
    if not len(energy):
        raise ValueError("Empty energy vector.")
    valid &= energy[np.minimum(np.arange(x.shape[1]),len(energy)-1)]>=silence_db
    chosen=(x>=PITCH_THRESHOLD*maximum[None,:])&valid[None,:]
    order=np.argsort(-x,axis=0)
    keep=np.zeros_like(chosen)
    np.put_along_axis(keep,order[:6],True,axis=0)
    roll=np.zeros((128,x.shape[1]))
    roll[PITCH_MIN:PITCH_MAX+1]=np.where(chosen&keep,x,0.)
    return roll

def pitch_counts(estimated, truth):
    p=estimated>0; t=truth>0
    active_p=p.any(axis=0); active_t=t.any(axis=0)
    lowest_p=np.argmax(p,axis=0); lowest_t=np.argmax(t,axis=0)
    return {"tp":int((p&t).sum()),"fp":int((p&~t).sum()),"fn":int((~p&t).sum()),
            "bass_correct":int((active_p&active_t&(lowest_p==lowest_t)).sum()),
            "bass_class_correct":int((active_p&active_t&(lowest_p%12==lowest_t%12)).sum()),
            "bass_reference":int(active_t.sum()),"frames":t.shape[1],
            "out_of_range_notes":int(t[:PITCH_MIN].sum()+t[PITCH_MAX+1:].sum())}

def pitch_metrics(counts):
    t,f,n=counts["tp"],counts["fp"],counts["fn"]
    return {"precision":safe_ratio(t,t+f),"recall":safe_ratio(t,t+n),"f1":safe_ratio(2*t,2*t+f+n),
            "lowest_pitch_accuracy":safe_ratio(counts["bass_correct"],counts["bass_reference"]),
            "lowest_pitch_class_accuracy":safe_ratio(counts["bass_class_correct"],counts["bass_reference"])}

def pursuit(spectrum):
    d=norm_columns(SYNTH)
    residual=norm_columns(np.maximum(spectrum,0.))
    x=np.zeros((49,residual.shape[1]))
    cols=np.arange(x.shape[1])
    for _ in range(6):
        similarity=d.T@residual
        similarity[x>0]=-np.inf
        index=similarity.argmax(axis=0)
        value=np.maximum(similarity[index,cols],0.)
        value[value<.06]=0.
        x[index,cols]+=value
        residual-=d[:,index]*value[None,:]
    return x

def decompose(spectrum, dictionary):
    d=norm_columns(dictionary)
    y=norm_columns(np.maximum(spectrum,0.))
    gram=d.T@d
    rhs=d.T@y
    step=1./max(np.linalg.norm(gram,ord=2),1e-12)
    x=np.zeros_like(rhs); z=x.copy(); momentum=1.
    for _ in range(40):
        next_x=np.maximum(z-step*(gram@z-rhs+.005),0.)
        next_momentum=(1+np.sqrt(1+4*momentum**2))/2
        z=next_x+(momentum-1)/next_momentum*(next_x-x)
        x,momentum=next_x,next_momentum
    return x

def progression(entry):
    return entry["id"].split("_",1)[1].split("-",1)[0]

def training_stats(cqt, roll):
    x=(roll[PITCH_MIN:PITCH_MAX+1]>0).astype(float)
    valid=(x.sum(axis=0)>0)&(roll[:PITCH_MIN].sum(axis=0)==0)&(roll[PITCH_MAX+1:].sum(axis=0)==0)&(cqt.sum(axis=0)>1e-10)
    x=norm_columns(x[:,valid],1); y=norm_columns(cqt[:,valid],1)
    return x@x.T,y@x.T,(x>0).sum(axis=1),int(valid.sum())

def empirical_dictionary(stats):
    gram=sum(s[0] for s in stats)
    rhs=sum(s[1] for s in stats)
    counts=sum(s[2] for s in stats)
    if not counts.any():
        raise ValueError("No usable empirical training frames.")
    ridge=max(.01*np.trace(gram)/len(gram),1e-6)
    gram=gram+ridge*np.eye(len(gram)); rhs=rhs+ridge*SYNTH
    step=1./max(np.linalg.norm(gram,ord=2),1e-12)
    d=SYNTH.copy()
    for _ in range(200):
        d=np.maximum(d-step*(d@gram-rhs),0.)
    mask=(counts>=20)&(d.sum(axis=0)>1e-12)
    d[:,~mask]=SYNTH[:,~mask]
    return norm_columns(d,1), {"learned_pitches":int(mask.sum()),"fallback_pitches":int((~mask).sum()),
                                "training_frames":int(sum(s[3] for s in stats))}

def fold_key(entry):
    return (entry["player"] if entry["player"] in PARTITIONS["development_00_03"] else "04-05",progression(entry)[-1])

def dictionary_training(entries, stats):
    dictionaries={}; metadata={}
    for entry in entries:
        key=fold_key(entry)
        if key in dictionaries:
            continue
        eligible=[q for q in entries if q["player"] in PARTITIONS["development_00_03"] and q["player"]!=key[0] and progression(q)[-1]!=key[1]]
        assert all(q["id"]!=entry["id"] and q["player"]!=entry["player"] and progression(q)[-1]!=progression(entry)[-1] for q in eligible)
        dictionaries[key],meta=empirical_dictionary([stats[q["id"]] for q in eligible])
        metadata["/".join(key)]={**meta,"training_recordings":len(eligible),"training_players":sorted({q["player"] for q in eligible}),"excluded_progression_group":key[1]}
    return dictionaries,metadata

QUALITIES = {
    "maj":(0,4,7),"min":(0,3,7),"7":(0,4,7,10),"maj7":(0,4,7,11),"min7":(0,3,7,10),
    "dim":(0,3,6),"dim7":(0,3,6,9),"hdim7":(0,3,6,10),"aug":(0,4,8),
    "sus2":(0,2,7),"sus4":(0,5,7),"maj6":(0,4,7,9),"min6":(0,3,7,9),
    "9":(0,2,4,7,10),"maj9":(0,2,4,7,11),"min9":(0,2,3,7,10),"add9":(0,2,4,7)
}
MAJOR_FAMILY={"maj","7","maj7","maj6","9","maj9","add9"}
MINOR_FAMILY={"min","min7","min6","min9"}

def plain_segments(labels,bounds,fps,duration):
    result=[]
    for i,label in enumerate(labels):
        a=min(duration,float(bounds[i])/fps); b=duration if i==len(labels)-1 else min(duration,float(bounds[i+1])/fps)
        a,b=round(a,4),round(b,4)
        if b<=a:
            continue
        if result and result[-1]["chord"]==label:
            result[-1]["end"]=b
        else:
            result.append({"start":a,"end":b,"chord":label})
    return result

def canonical_chord(label):
    label=str(label).strip()
    if label=="N":
        return "N"
    if label in M1_CHORDS:
        return chord_root(label)+(":min" if label.endswith("m") else ":maj")
    root=original_root(label)
    if root not in M1_NOTES:
        return None
    match=re.fullmatch(r"[A-G][#b]*(?::([^/]+))?(?:/[^/]+)?",label)
    if not match:
        return None
    quality=match.group(1) or "maj"
    quality={"6":"maj6","m":"min","m7":"min7","sus":"sus4","maj(9)":"add9","min(9)":"min(add9)"}.get(quality,quality)
    return root+":"+quality if quality in QUALITIES else None

def project_chord(label):
    if label=="N":
        return label
    root,quality=label.split(":")
    if quality in MAJOR_FAMILY:
        return root
    if quality in MINOR_FAMILY:
        return root+"m"
    return "OTHER"

def expanded_prediction(a, roll, energy, baseline, extended):
    qualities=tuple(QUALITIES) if extended else ("maj","min")
    labels=[root+":"+q for root in M1_NOTES for q in qualities]+["N"]
    roots=np.repeat(np.arange(12),len(qualities))
    templates=np.zeros((len(labels)-1,12))
    for j,r in enumerate(roots):
        templates[j,(r+np.asarray(QUALITIES[qualities[j%len(qualities)]]))%12]=1.
    presence=np.zeros((12,roll.shape[1]))
    for p in range(128):
        presence[p%12]+=roll[p]>0
    presence=(presence>0).astype(float)
    _,bass=features_from_roll(roll)
    bounds=baseline["boundaries"]
    def scores(ch,b,quiet):
        overlap=ch@templates.T
        value=2*overlap/np.maximum(ch.sum(axis=1,keepdims=True)+templates.sum(axis=1),1e-12)
        value+=.12*b[:,roots]
        result=np.column_stack([value,np.full(len(ch),-.3)])
        result[quiet,:-1]=-2.; result[quiet,-1]=1.
        return result
    mean=lambda matrix: np.stack([matrix[:,l:r].mean(axis=1) for l,r in zip(bounds[:-1],bounds[1:])])
    e=scores(mean(presence),mean(bass),baseline["silence"])
    cost=np.full((len(labels),len(labels)),-.12)
    np.fill_diagonal(cost,0.)
    value=e[0].copy(); back=np.zeros(e.shape,dtype=np.int32)
    for i in range(1,len(e)):
        choices=value[:,None]+cost
        back[i]=choices.argmax(axis=0)
        value=choices[back[i],np.arange(len(labels))]+e[i]
    seq=np.zeros(len(e),dtype=int); seq[-1]=value.argmax()
    for i in range(len(e)-2,-1,-1):
        seq[i]=back[i+1,seq[i+1]]
    en=np.asarray(energy).reshape(-1)
    quiet=en[np.minimum(np.arange(roll.shape[1]),len(en)-1)]<a.silence_db
    frame_scores=scores(presence.T,bass.T,quiet)
    fps=a.sample_rate/a.hop_length
    refined=m2_refine(seq,bounds,frame_scores,fps)
    full=plain_segments([labels[i] for i in seq],refined,fps,baseline["duration"])
    projected=validate_segments([{**s,"chord":project_chord(s["chord"])} for s in full],baseline["duration"])
    return projected,full

def expanded_counts(reference, predicted, duration):
    raw=sorted([{"start":float(s["start"]),"end":float(s["end"]),"chord":s["original_chord"]} for s in reference["original_segments"]],key=lambda s:s["start"])
    cuts=m1_boundaries(duration,raw,predicted)
    mid=[(a+b)/2 for a,b in zip(cuts[:-1],cuts[1:])]
    totals=Counter(); unsupported=Counter()
    for r,p,w in zip(label_values(raw,mid,"U"),label_values(predicted,mid,"N"),np.diff(cuts)):
        canonical=canonical_chord(r); root=original_root(r)
        if root not in M1_NOTES:
            continue
        totals["root_seconds"]+=float(w)
        totals["root_correct_seconds"]+=float(w)*(p.split(":")[0]==root)
        if canonical is None:
            unsupported[str(r).split(":",1)[-1].split("/",1)[0]]+=float(w)
            continue
        totals["supported_seconds"]+=float(w)
        totals["exact_correct_seconds"]+=float(w)*(canonical==p)
    return dict(totals),dict(unsupported)

def expanded_metrics(counts):
    return {"exact_chord_accuracy":safe_ratio(counts.get("exact_correct_seconds",0),counts.get("supported_seconds",0)),
            "root_accuracy":safe_ratio(counts.get("root_correct_seconds",0),counts.get("root_seconds",0)),
            "coverage_of_root_eligible":safe_ratio(counts.get("supported_seconds",0),counts.get("root_seconds",0))}

def merge_counts(items):
    out=Counter()
    for item in items:
        out.update(item)
    return dict(out)

def compact_eval(entry,pred,duration):
    ev=evaluate_reference(entry,"performed",{"chords":pred},pred)
    t=ev["totals"]; trans=ev["transitions"]; roots=ev["extended_roots"]
    counts={"duration":float(duration),"harmonic":t.get("harmonic",0.),"evaluated":t.get("evaluated",0.),
            "chord_correct":t.get("correct_harmonic",0.),"root_correct":t.get("correct_root",0.),
            "extended_duration":roots["evaluated_duration"],"extended_correct":roots["correct_duration"]}
    for prefix,source in (("transition",trans),("temporal",trans["temporal"])):
        for key in ("expected","predicted","matched"):
            counts[prefix+"_"+key]=source[key]
    mistakes=sorted(((float(v),x,y) for x,guesses in ev["confusion_matrix"].items() if x in M1_CHORDS for y,v in guesses.items() if x!=y and v>EPSILON),reverse=True)[:3]
    return counts,[{"expected":x,"predicted":y,"seconds":round(v,4)} for v,x,y in mistakes]

def harmony_metrics(c):
    return {"coverage":safe_ratio(c["evaluated"],c["duration"]),
            "chord_accuracy":safe_ratio(c["chord_correct"],c["harmonic"]),
            "root_accuracy":safe_ratio(c["root_correct"],c["harmonic"]),
            "extended_root_accuracy":safe_ratio(c["extended_correct"],c["extended_duration"]),
            "transition_f1":safe_ratio(2*c["transition_matched"],c["transition_expected"]+c["transition_predicted"]),
            "temporal_f1":safe_ratio(2*c["temporal_matched"],c["temporal_expected"]+c["temporal_predicted"])}

def paired_counts(expected, base, other, duration):
    cuts=m1_boundaries(duration,expected,base,other)
    mid=[(a+b)/2 for a,b in zip(cuts[:-1],cuts[1:])]
    recovered=regressed=0.
    for e,b,o,w in zip(label_values(expected,mid,"U"),label_values(base,mid,"OTHER"),label_values(other,mid,"OTHER"),np.diff(cuts)):
        if e not in M1_CHORDS:
            continue
        recovered+=float(w)*(b!=e and o==e)
        regressed+=float(w)*(b==e and o!=e)
    return {"recovered_seconds":recovered,"regressed_seconds":regressed}

def compact_save(path,data,pretty=False):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    with tmp.open("w",encoding="utf-8") as f:
        json.dump(data,f,ensure_ascii=False,allow_nan=False,indent=2 if pretty else None,separators=None if pretty else (",",":"))
    tmp.replace(path)

NF_PARAMETERS = {"presence_scale":.55,"bass_bonus":.12,"root_prior":.12,
                 "family_prior":.18,"root_candidates":3,"extension_margin":.035,
                 "transition_penalty":.12}

def nf_predictions(a,raw,audio,high_cache,sha,prepared=None,only_fallback=False):
    c,b,energy,duration=prepared if prepared is not None else l3_features(a,raw,{},audio,high_cache,sha)[:4]
    expert=m2_prepare_expert(a,(c,b,energy,duration))
    base=m2_control(expert)
    pred={CONTROL:base}
    full={CONTROL:[{**s,"chord":canonical_chord(s["chord"]) or "N"} for s in base]}
    qualities=tuple(QUALITIES)
    labels=[r+":"+q for r in M1_NOTES for q in qualities]+["N"]
    roots=np.repeat(np.arange(12),len(qualities))
    projected=[project_chord(x) for x in labels]
    families=np.array([M1_CHORDS.index(x) if x in M1_CHORDS else -1 for x in projected[:-1]])
    templates=np.zeros((len(roots),12))
    for j,r in enumerate(roots):
        templates[j,(r+np.asarray(QUALITIES[qualities[j%len(qualities)]]))%12]=1.
    triad_indices=np.array([r*len(qualities)+qualities.index("maj" if i%2==0 else "min")
                            for r in range(12) for i in range(2)])
    extensions=(families>=0)&~np.isin(np.arange(len(roots)),triad_indices)
    ext_idx=np.flatnonzero(extensions)
    bounds=expert["boundaries"]
    fps=a.sample_rate/a.hop_length
    refined_control=m2_refine(expert["sequence"],bounds,expert["frame_emissions"],fps)
    params=NF_PARAMETERS
    presence=np.clip(c/np.maximum(c.max(axis=0),1e-12)/params["presence_scale"],0,1)
    bass=b/np.maximum(b.max(axis=0),1e-12)
    def mean(x):
        return np.stack([x[:,l:r].mean(axis=1) for l,r in zip(bounds[:-1],bounds[1:])])
    def evidence(ch,low,prior,quiet):
        overlap=ch@templates.T
        direct=2*overlap/np.maximum(ch.sum(axis=1,keepdims=True)+templates.sum(axis=1),1e-12)
        direct+=params["bass_bonus"]*low[:,roots]
        p=prior[:,:24]
        p=(p-p.min(axis=1,keepdims=True))/np.maximum(np.ptp(p,axis=1,keepdims=True),1e-12)
        rp=p.reshape(-1,12,2).max(axis=2)
        fp=np.zeros_like(direct)
        valid=families>=0
        fp[:,valid]=p[:,families[valid]]
        fp[:,~valid]=rp[:,roots[~valid]]*.5
        hier=direct+params["root_prior"]*rp[:,roots]+params["family_prior"]*fp
        def finish(x):
            result=np.column_stack([x,np.full(len(x),-.3)])
            result[quiet,:-1]=-1e3
            result[quiet,-1]=1.
            return result
        return finish(direct),finish(hier),rp
    en=np.asarray(energy).reshape(-1)
    quiet=en[np.minimum(np.arange(c.shape[1]),len(en)-1)]<a.silence_db
    sd,sh,rp=evidence(mean(presence),mean(bass),expert["scores"],expert["silence"])
    fd,fh,_=evidence(presence.T,bass.T,expert["frame_emissions"],quiet)
    def margin_gate(x):
        x=x.copy()
        tri=x[:,triad_indices[families[ext_idx]]]
        ext=x[:,ext_idx]
        x[:,ext_idx]=ext-np.maximum(0,params["extension_margin"]-(ext-tri))
        return x
    top=np.argsort(rp,axis=1,kind="stable")[:,-params["root_candidates"]:]
    permitted=(roots[None,:,None]==top[:,None,:]).any(axis=2)
    restricted=sh.copy()
    restricted[:,:-1]=np.where(permitted,restricted[:,:-1],-1e3)
    # Fixed-family fallback: hold the entire control path and its refined boundaries.
    fallback=margin_gate(sh)
    states=np.asarray(expert["sequence"])
    allowed=np.array([np.asarray(projected)==a.chord_names[int(j)] for j in states])
    fallback=np.where(allowed,fallback,-1e9)
    # Control silence wins even if the alternative spectral energy mask disagrees.
    fallback[states==len(M1_CHORDS),-1]=1.
    cost=np.full((len(labels),len(labels)),-params["transition_penalty"])
    np.fill_diagonal(cost,0.)
    def decode(e):
        val=e[0].copy(); back=np.zeros(e.shape,dtype=np.int32)
        for i in range(1,len(e)):
            choices=val[:,None]+cost
            back[i]=choices.argmax(axis=0)
            val=choices[back[i],np.arange(len(labels))]+e[i]
        seq=np.empty(len(e),dtype=int); seq[-1]=val.argmax()
        for i in range(len(e)-2,-1,-1):
            seq[i]=back[i+1,seq[i+1]]
        return seq
    for name,e,f in (("NF-01-DIRECT",sd,fd),("NF-02-HIER",sh,fh),
                     ("NF-03-TOP3",restricted,fh),("NF-04-MARGIN",margin_gate(sh),margin_gate(fh)),
                     ("NF-05-FALLBACK",fallback,margin_gate(fh))):
        if only_fallback and name!="NF-05-FALLBACK":
            continue
        seq=decode(e)
        fixed=name=="NF-05-FALLBACK"
        refined=refined_control if fixed else m2_refine(seq,bounds,f,fps)
        full[name]=plain_segments([labels[j] for j in seq],refined,fps,float(duration))
        p=validate_segments([{**x,"chord":project_chord(x["chord"])} for x in full[name]],float(duration))
        if fixed:
            cuts=m1_boundaries(float(duration),base,p)
            mid=[(l+r)/2 for l,r in zip(cuts[:-1],cuts[1:])]
            if label_values(base,mid,"N")!=label_values(p,mid,"N"):
                raise ValueError("NF fallback changed the control chord path")
            p=base
        pred[name]=p
    return pred,{},full

NG_PARAMETERS={"persistence_level":.28,"persistence_fraction":.65,"continuous_fraction":.40,
               "contrast_base_ratio":.45,"contrast_outside_margin":.05,
               "octave_relative_level":.18,"octave_fraction":.40,"octave_min_bands":2,"consensus_votes":2}
NG_NF_HISTORY={"development_00_03":53.8999,"former_holdout_04_05":54.3680}
NG_BASE_EXACT_HISTORY={"development_00_03":62.8523,"former_holdout_04_05":50.3641}
NG_DIAGNOSTIC_KEYS=("supported_seconds","correct_triad_seconds","correct_extended_seconds",
                    "correct_other_seconds","wrong_root_seconds","wrong_family_seconds",
                    "inserted_extension_seconds","omitted_extension_seconds","confused_extension_seconds",
                    "other_quality_error_seconds","reference_triad_seconds","reference_extended_seconds",
                    "same_family_triad_seconds","same_family_extended_seconds")

def ng_votes(ch,octaves,base_pcs,extra_pcs,params=NG_PARAMETERS):
    rel=ch/np.maximum(ch.max(axis=0),1e-12)
    extra=rel[extra_pcs]
    active=extra>=params["persistence_level"]
    def longest(mask):
        padded=np.r_[False,mask,False].astype(int)
        changes=np.flatnonzero(np.diff(padded))
        return int((changes[1::2]-changes[::2]).max()) if len(changes) else 0
    persistent=bool(np.all(active.mean(axis=1)>=params["persistence_fraction"]) and
                    all(longest(x)/len(x)>=params["continuous_fraction"] for x in active))
    outside=[j for j in range(12) if j not in base_pcs and j not in extra_pcs]
    strength=extra.mean(axis=1)
    base_strength=float(np.median(rel[base_pcs].mean(axis=1)))
    outside_strength=float(rel[outside].mean(axis=1).max()) if outside else 0.
    discriminative=bool(np.all(strength>=params["contrast_base_ratio"]*base_strength) and
                        np.all(strength>=outside_strength+params["contrast_outside_margin"]))
    # Require support in distinct estimated pitch registers, not just a loud chroma bin.
    # Each register is measured relative to the strongest activation in the guitar range.
    bands=(octaves[:,extra_pcs,:]>=params["octave_relative_level"]).mean(axis=2)>=params["octave_fraction"]
    octave_agree=bool(np.all(bands.sum(axis=0)>=params["octave_min_bands"]))
    return persistent,discriminative,octave_agree

def ng_predictions(a,raw,audio,high_cache,sha):
    activation_cache={}
    prepared=l3_features(a,raw,activation_cache,audio,high_cache,sha)[:4]
    chroma,bass,energy,duration=prepared
    pred,_,full=nf_predictions(a,raw,audio,high_cache,sha,prepared=prepared,only_fallback=True)
    high=high_cached_activations(a,raw,activation_cache,audio,high_cache,sha).copy()
    high[:16]=0.; high[65:]=0.
    high/=np.maximum(high.max(axis=0,keepdims=True),1e-12)
    octaves=high.reshape(7,12,-1)
    names=RECIPES["N-G"][2:]
    for n in names:
        pred[n]=pred[CONTROL]
        full[n]=[]
    fps=a.sample_rate/a.hop_length
    for seg in full["NF-05-FALLBACK"]:
        label=seg["chord"]
        votes=(True,True,True)
        basic=label
        if label!="N":
            root,quality=label.split(":")
            if quality in MAJOR_FAMILY|MINOR_FAMILY:
                family="min" if quality in MINOR_FAMILY else "maj"
                basic=root+":"+family
                if quality!=family:
                    r=M1_NOTES.index(root)
                    base_pcs=[(r+j)%12 for j in QUALITIES[family]]
                    extra_pcs=[(r+j)%12 for j in QUALITIES[quality] if j not in QUALITIES[family]]
                    lo,hi=np.searchsorted(np.arange(chroma.shape[1])/fps,[seg["start"],seg["end"]],side="left")
                    votes=ng_votes(chroma[:,lo:hi],octaves[:,:,lo:hi],base_pcs,extra_pcs) if hi>lo and extra_pcs else (False,False,False)
        decisions=(*votes,sum(votes)>=NG_PARAMETERS["consensus_votes"])
        for n,accept in zip(names,decisions):
            selected=label if accept else basic
            out=full[n]
            if out and out[-1]["chord"]==selected and abs(out[-1]["end"]-seg["start"])<1e-6:
                out[-1]["end"]=seg["end"]
            else:
                out.append({**seg,"chord":selected})
    for n in names:
        cuts=m1_boundaries(float(duration),pred[CONTROL],full[n])
        mid=[(l+r)/2 for l,r in zip(cuts[:-1],cuts[1:])]
        if label_values(pred[CONTROL],mid,"N")!=[project_chord(x) for x in label_values(full[n],mid,"N")]:
            raise ValueError("NG changed the control chord path")
    return pred,{},full

def ng_diagnostics(reference,predicted,duration):
    raw=sorted([{"start":float(s["start"]),"end":float(s["end"]),"chord":s["original_chord"]} for s in reference["original_segments"]],key=lambda s:s["start"])
    cuts=m1_boundaries(duration,raw,predicted)
    mid=[(a+b)/2 for a,b in zip(cuts[:-1],cuts[1:])]
    counts=dict.fromkeys(NG_DIAGNOSTIC_KEYS,0.)
    triads={"maj","min"}
    expanded=(MAJOR_FAMILY|MINOR_FAMILY)-triads
    for r,p,w in zip(label_values(raw,mid,"U"),label_values(predicted,mid,"N"),np.diff(cuts)):
        r=canonical_chord(r)
        if r is None or r=="N" or r.split(":")[0] not in M1_NOTES:
            continue
        w=float(w); counts["supported_seconds"]+=w
        rr,rq=r.split(":")
        pr,pq=p.split(":") if ":" in p else (p,None)
        if rq in triads:
            counts["reference_triad_seconds"]+=w
        elif rq in expanded:
            counts["reference_extended_seconds"]+=w
        same_family=rr==pr and project_chord(r)==project_chord(p)
        if same_family and rq in triads:
            counts["same_family_triad_seconds"]+=w
        elif same_family and rq in expanded:
            counts["same_family_extended_seconds"]+=w
        if r==p:
            key="correct_triad" if rq in triads else "correct_extended" if rq in expanded else "correct_other"
        elif rr!=pr:
            key="wrong_root"
        elif not same_family:
            key="wrong_family"
        elif rq in triads and pq in expanded:
            key="inserted_extension"
        elif rq in expanded and pq in triads:
            key="omitted_extension"
        elif rq in expanded and pq in expanded:
            key="confused_extension"
        else:
            key="other_quality_error"
        counts[key+"_seconds"]+=w
    classified=sum(counts[k] for k in NG_DIAGNOSTIC_KEYS[1:10])
    if abs(classified-counts["supported_seconds"])>1e-6:
        raise ValueError("NG diagnostic accounting mismatch")
    return counts

def ng_diagnostic_metrics(c):
    return {"false_extension_rate_on_correct_family_triads":safe_ratio(c["inserted_extension_seconds"],c["same_family_triad_seconds"]),
            "omitted_extension_rate_on_correct_family_extended":safe_ratio(c["omitted_extension_seconds"],c["same_family_extended_seconds"]),
            "confused_extension_rate_on_correct_family_extended":safe_ratio(c["confused_extension_seconds"],c["same_family_extended_seconds"]),
            "exact_extended_accuracy":safe_ratio(c["correct_extended_seconds"],c["reference_extended_seconds"]),
            "exact_triad_accuracy":safe_ratio(c["correct_triad_seconds"],c["reference_triad_seconds"])}

def predictions_for(stage,entry,a,raw,roll,audio,high_cache,dictionary):
    if stage=="N-G":
        return ng_predictions(a,raw,audio,high_cache,entry["sha256"])
    if stage in ("N-F","N-G"):
        return nf_predictions(a,raw,audio,high_cache,entry["sha256"])
    duration=float(raw[2]); energy=raw[1]; a_cache={}
    pred={}; notes={}; full={}
    if stage=="N-E":
        nc,nb=features_from_roll(roll)
        baseline=m2_prepare_expert(a,(nc,nb,energy,duration))
        pred["NA-BOTH"]=m2_control(baseline)
        full["NA-BOTH"]=[{**s,"chord":canonical_chord(s["chord"]) or "N"} for s in pred["NA-BOTH"]]
        for name in ("NE-TRIAD","NE-EXPANDED"):
            pred[name],full[name]=expanded_prediction(a,roll,energy,baseline,name=="NE-EXPANDED")
        return pred,notes,full
    c,b,_,_=l3_features(a,raw,a_cache,audio,high_cache,entry["sha256"])[:4]
    pred[CONTROL]=m2_control(m2_prepare_expert(a,(c,b,energy,duration)))
    high=high_cached_activations(a,raw,a_cache,audio,high_cache,entry["sha256"])[16:65]
    r=active_notes(high,energy,a.silence_db)
    notes["NNLS-HIGH"]=pitch_counts(r,roll)
    def classify(name,chroma,bass):
        pred[name]=m2_control(m2_prepare_expert(a,(chroma,bass,energy,duration)))
    rc,rb=features_from_roll(r,True)
    if stage=="N-B":
        classify("NB-CHROMA",rc,b)
        classify("NB-BASS",c,rb)
        classify("NB-BOTH",rc,rb)
        soft,_=features_from_roll(r)
        classify("NB-SOFT",soft,rb)
        rp=active_notes(pursuit(raw[0]),energy,a.silence_db)
        notes["PURSUIT"]=pitch_counts(rp,roll)
        classify("NB-PURSUIT",*features_from_roll(rp,True))
    else:
        for name,d in (("NC-SYNTH",SYNTH),("NC-EMPIRICAL",dictionary)):
            rr=active_notes(decompose(raw[0],d),energy,a.silence_db)
            notes[name]=pitch_counts(rr,roll)
            classify(name,*features_from_roll(rr,True))
    return pred,notes,full

def group(rows,stage,detail=True):
    recipes=RECIPES[stage]
    metrics={n:harmony_metrics(merge_counts(r["counts"][n] for r in rows)) for n in recipes}
    base=metrics[recipes[0]]
    out={"recordings":len(rows),"metrics":metrics,
         "delta_pp":{n:{m:metrics[n][m]-base[m] if metrics[n][m] is not None and base[m] is not None else None for m in M1_METRICS} for n in recipes},
         "paired_seconds":{n:merge_counts(r["paired"][n] for r in rows) for n in recipes}}
    if stage in ("N-C","N-E"):
        first,second=recipes[1:]
        out["candidate_vs_matched_control_pp"]={m:metrics[second][m]-metrics[first][m] if metrics[second][m] is not None and metrics[first][m] is not None else None for m in M1_METRICS}
    methods=rows[0]["pitch"]
    if methods:
        out["pitch_metrics"]={n:pitch_metrics(merge_counts(r["pitch"][n] for r in rows)) for n in methods}
        out["pitch_counts"]={n:merge_counts(r["pitch"][n] for r in rows) for n in methods}
    if stage in ("N-E","N-F","N-G"):
        out["expanded_metrics"]={n:expanded_metrics(merge_counts(r["expanded"][n] for r in rows)) for n in recipes}
        if stage in ("N-F","N-G"):
            out["expanded_delta_pp"]={n:{k:(v-out["expanded_metrics"][recipes[0]][k]) if v is not None and out["expanded_metrics"][recipes[0]][k] is not None else None for k,v in m.items()} for n,m in out["expanded_metrics"].items()}
        out["unsupported_qualities_seconds"]=dict(Counter(merge_counts(r["unsupported"] for r in rows)).most_common(12))
    if stage=="N-G":
        dc={n:merge_counts(r["extension_diagnostics"][n] for r in rows) for n in recipes}
        out["extension_diagnostic_metrics"]={n:ng_diagnostic_metrics(c) for n,c in dc.items()}
        if detail:
            out["extension_diagnostic_seconds"]=dc
    if not detail:
        for key in ("paired_seconds","pitch_counts","delta_pp","unsupported_qualities_seconds","candidate_vs_matched_control_pp"):
            out.pop(key,None)
    return out

def run_stage(stage,entries,paths,hashes,env,cache,high_cache,keep_checkpoints=False):
    started=time.perf_counter()
    signature=hashlib.sha256(json.dumps([env,stage,hashes],sort_keys=True).encode()).hexdigest()[:16]
    directory=DATASET_DIR/"ablation"/signature/"full"/stage
    cps=directory/"checkpoints"; cps.mkdir(parents=True,exist_ok=True)
    print(f"{VERSION} | {stage} | {len(RECIPES[stage])} configurations",flush=True)
    print("Reports:",directory,flush=True)
    models={}; model_meta={}
    if stage=="N-C":
        print("Estimating empirical dictionaries from development-only recordings...",flush=True)
        stats={}
        a=analyzer_instance()
        for e in entries:
            if e["player"] not in PARTITIONS["development_00_03"]:
                continue
            raw=raw_features(ARIA(BASE),DATASET_DIR/e["audio"],cache/(e["sha256"]+".npz"))
            roll,_=note_roll(paths[e["id"]],raw[0].shape[1],a.sample_rate/a.hop_length)
            stats[e["id"]]=training_stats(raw[0],roll)
        models,model_meta=dictionary_training(entries,stats)
        print(f"Built {len(models)} player/progression-excluded dictionaries.",flush=True)
    rows=[]
    for i,e in enumerate(entries,1):
        id=e["id"]; cp=cps/(id+".json")
        if cp.exists():
            row=load_json(cp)
            if row.get("signature")==signature and set(row.get("counts",{}))==set(RECIPES[stage]):
                rows.append(row); print(f"[{i}/{len(entries)}] {id} resumed",flush=True); continue
        a=analyzer_instance(); audio=DATASET_DIR/e["audio"]
        raw=raw_features(ARIA(BASE),audio,cache/(e["sha256"]+".npz"))
        duration=float(raw[2])
        if abs(duration-float(e["duration"]))>.05:
            raise ValueError(f"Duration mismatch: {id}")
        roll,note_count=(None,None) if stage in ("N-F","N-G") else note_roll(paths[id],raw[0].shape[1],a.sample_rate/a.hop_length)
        prediction,pitch,full=predictions_for(stage,e,a,raw,roll,audio,high_cache,models.get(fold_key(e)))
        reference,expected=load_guitarset_reference(e,"performed")
        counts={}; mistakes={}; paired={}; expanded={}; unsupported={}; diagnostic={}
        base=prediction[RECIPES[stage][0]]
        for name,p in prediction.items():
            counts[name],mistakes[name]=compact_eval(e,p,duration)
            paired[name]=paired_counts(expected,base,p,float(reference["duration"]))
            if abs((counts[name]["chord_correct"]-counts[RECIPES[stage][0]]["chord_correct"])-(paired[name]["recovered_seconds"]-paired[name]["regressed_seconds"]))>.005:
                raise ValueError(f"Evaluator mismatch: {id} {name}")
            if stage in ("N-E","N-F","N-G"):
                expanded[name],unsupported=expanded_counts(reference,full[name],float(reference["duration"]))
                if stage=="N-G":
                    diagnostic[name]=ng_diagnostics(reference,full[name],float(reference["duration"]))
                    dc=diagnostic[name]
                    if abs(dc["supported_seconds"] - expanded[name].get("supported_seconds", 0.0)) > 1e-6 or abs(sum(dc[k] for k in ("correct_triad_seconds", "correct_extended_seconds", "correct_other_seconds")) - expanded[name].get("exact_correct_seconds", 0.0)) > 1e-6:
                        raise ValueError("NG exact evaluation mismatch")
        row={"signature":signature,"id":id,"player":e["player"],"style":e["style"],"note_events":note_count,"counts":counts,"paired":paired,"pitch":pitch,"expanded":expanded,"unsupported":unsupported,"top_confusions":mistakes}
        if stage=="N-G":
            row["extension_diagnostics"]=diagnostic
        compact_save(cp,row); rows.append(row)
        print(f"[{i}/{len(entries)}] {id}",flush=True)
    groups={}; reproduction={}; base=RECIPES[stage][0]
    history=ORACLE_HISTORY if stage=="N-E" else BASE_HISTORY
    for partition,players in PARTITIONS.items():
        rs=[r for r in rows if r["player"] in players]
        g=group(rs,stage)
        g["by_genre"]={style:group([r for r in rs if r["style"]==style],stage,detail=False) for style in sorted({r["style"] for r in rs})}
        g["by_player"]={player:group([r for r in rs if r["player"]==player],stage,detail=False) for player in players}
        groups[partition]=g
        reproduction[partition]={m:abs(g["metrics"][base][m]-v)<=.001 for m,v in zip(M1_METRICS,history[partition])}
        if stage=="N-G":
            reproduction[partition]["nf_fallback_exact"]=abs(g["expanded_metrics"]["NF-05-FALLBACK"]["exact_chord_accuracy"]-NG_NF_HISTORY[partition])<=.001
            reproduction[partition]["l5_exact"]=abs(g["expanded_metrics"][CONTROL]["exact_chord_accuracy"]-NG_BASE_EXACT_HISTORY[partition])<=.001
        print("\n"+partition,flush=True)
        for name,m in g["metrics"].items():
            print(name," | ".join(f"{k}: {show(m[k])}" for k in M1_METRICS))
        for name,m in g.get("pitch_metrics",{}).items():
            print(name,"notes:", " | ".join(f"{k}: {show(m[k])}" for k in m))
        for name,m in g.get("expanded_metrics",{}).items():
            print(name,"expanded:", " | ".join(f"{k}: {show(m[k])}" for k in m))
        if stage=="N-G":
            for n,m in g["extension_diagnostic_metrics"].items():
                print(n,"extensions:"," | ".join(f"{k}: {show(v)}" for k,v in m.items()))
    criteria={}
    for part,g in groups.items():
        criteria[part]={}
        for n in RECIPES[stage][1:]:
            d=g["delta_pp"][n]
            criteria[part][n]={"chord_gain_at_least_1pp":d["chord_accuracy"] is not None and d["chord_accuracy"]>=1.,
                               "no_other_loss_over_half_pp":all(d[m] is not None and d[m]>=-.5 for m in M1_METRICS[1:])}
            if stage in ("N-F","N-G"):
                exact=g["expanded_delta_pp"][n]["exact_chord_accuracy"]
                criteria[part][n].update({
                    "exact_gain_at_least_5pp":exact is not None and exact>=5.,
                    "chord_gain_at_least_half_pp":d["chord_accuracy"] is not None and d["chord_accuracy"]>=.5,
                    "chord_preserved_within_half_pp":d["chord_accuracy"] is not None and d["chord_accuracy"]>=-.5,
                    "no_genre_chord_loss_over_1pp":all(x["metrics"][n]["chord_accuracy"] is not None and x["metrics"][base]["chord_accuracy"] is not None and x["metrics"][n]["chord_accuracy"]-x["metrics"][base]["chord_accuracy"]>=-1. for x in g["by_genre"].values())})
            if stage=="N-G":
                exact=g["expanded_metrics"][n]["exact_chord_accuracy"]
                ref=g["expanded_metrics"]["NF-05-FALLBACK"]["exact_chord_accuracy"]
                criteria[part][n]["exact_gain_vs_fallback_at_least_1pp"]=exact is not None and ref is not None and exact-ref>=1.
                criteria[part][n]["exact_no_genre_loss_over_1pp"]=all(x["expanded_delta_pp"][n]["exact_chord_accuracy"] is not None and x["expanded_delta_pp"][n]["exact_chord_accuracy"]>=-1. for x in g["by_genre"].values())
    critical=[]
    for r in rows:
        m=harmony_metrics(r["counts"][base])
        if r["id"] in CRITICAL_IDS or (m["chord_accuracy"] is not None and m["chord_accuracy"]<=5.):
            critical.append({"id":r["id"],"style":r["style"],"coverage":m["coverage"],"accuracy":{n:harmony_metrics(c)["chord_accuracy"] for n,c in r["counts"].items()},"top_confusions":r["top_confusions"][base]})
    csv_path=directory/"per_recording.csv"
    fields=["id","player","style","experiment",*M1_METRICS,"coverage","recovered_seconds","regressed_seconds","note_events"]
    with csv_path.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
        for r in rows:
            for n,c in r["counts"].items():
                w.writerow({"id":r["id"],"player":r["player"],"style":r["style"],"experiment":n,**harmony_metrics(c),**r["paired"][n],"note_events":r["note_events"]})
    if stage in ("N-E","N-F","N-G"):
        with (directory/"expanded_metrics.csv").open("w",encoding="utf-8-sig",newline="") as f:
            w=csv.writer(f); w.writerow(["id","player","style","experiment","exact_chord_accuracy","root_accuracy","coverage_of_root_eligible"])
            for r in rows:
                for n,c in r["expanded"].items():
                    w.writerow([r["id"],r["player"],r["style"],n,*expanded_metrics(c).values()])
    if stage=="N-G":
        with (directory/"extension_diagnostics.csv").open("w",encoding="utf-8-sig",newline="") as f:
            w=csv.writer(f); w.writerow(["id","player","style","experiment",*NG_DIAGNOSTIC_KEYS])
            for r in rows:
                for n,c in r["extension_diagnostics"].items():
                    w.writerow([r["id"],r["player"],r["style"],n,*[c[k] for k in NG_DIAGNOSTIC_KEYS]])
    if stage not in ("N-F","N-G"):
        with (directory/"note_metrics.csv").open("w",encoding="utf-8-sig",newline="") as f:
            w=csv.writer(f); w.writerow(["id","player","style","method","precision","recall","f1","lowest_pitch_accuracy","lowest_pitch_class_accuracy"])
            for r in rows:
                for n,c in r["pitch"].items():
                    m=pitch_metrics(c)
                    w.writerow([r["id"],r["player"],r["style"],n,*m.values()])
    report={"version":VERSION,"stage":stage,"signature":signature,"environment":env,
            "elapsed_seconds":time.perf_counter()-started,"recordings":len(rows),"configurations":len(RECIPES[stage]),
            "logical_evaluations":len(rows)*len(RECIPES[stage]),"primary_hypothesis":PRIMARY[stage],"control_reproduction":reproduction,
            "control_reproduction_ok":all(all(x.values()) for x in reproduction.values()),
            "protocol":{"annotation_input_for_diagnostic_only":stage=="N-E","NC_training_only_notes":stage=="N-C",
                        "former_holdout_is_not_independent":True,"note_reference_frame_grid":"CQT frame starts; MIDI rounded to nearest semitone",
                        "pitch_range":[PITCH_MIN,PITCH_MAX],"relative_threshold":PITCH_THRESHOLD,"max_polyphony":6,"NC_dictionary_fit":"nonnegative regularized regression on annotated mixtures; synthetic fallback for sparse pitches",
                        "NC_progression_split":"all arrangement families sharing the final progression number excluded together; both 04/05 excluded from training",
                        "expanded_projection":"major/minor families only; dim/aug/sus map to OTHER; separate supported exact metric ignores inversions",
                        "report_format":"summary only; compact checkpoints; scalar per-record CSV; no error interval arrays or full confusion matrices"},
            "groups":groups,"criteria":criteria,"critical_cases":critical,"dictionary_training":model_meta}
    if stage in ("N-F","N-G"):
        report["protocol"].update({"annotation_input_for_inference":False,"annotation_use":"evaluation only",
                                   "nf_parameters":NF_PARAMETERS,"nf_fallback":"fixed control chord path and boundaries",
                                   "nf_coverage_comparison":"identical supported vocabulary to N-E"})
        report["recipes"]=list(RECIPES[stage])
        report["control_config"]=CONFIGS[CONTROL]
    if stage=="N-G":
        report["protocol"].update({"ng_parameters":NG_PARAMETERS,"ng_strategy":"veto NF-05 extensions only; never add a new candidate or change the conventional path","ng_octave_evidence":"high-resolution NNLS guitar-pitch activations; multiple register support is a hypothesis, not a musical requirement","ng_diagnostic_scope":"supported original qualities, time-weighted; extension error categories conditional on correct root and family"})
    compact_save(directory/"ablation.json",report,True)
    if stage in ("N-F","N-G") and report["control_reproduction_ok"] and not keep_checkpoints:
        required=[directory/"ablation.json",csv_path,directory/"expanded_metrics.csv"]
        if stage=="N-G":
            required.append(directory/"extension_diagnostics.csv")
        if all(p.is_file() and p.stat().st_size>0 for p in required) and len(rows)==len(entries):
            for r in rows:
                (cps/(r["id"]+".json")).unlink(missing_ok=True)
            if not any(cps.iterdir()):
                cps.rmdir()
            print(f"{stage} completed: compact checkpoints removed.",flush=True)
    print("Control reproduction:",report["control_reproduction_ok"],flush=True)
    print("Elapsed seconds:",round(report["elapsed_seconds"],2),flush=True)
    print("Report bytes:",(directory/"ablation.json").stat().st_size,flush=True)
    print("Reports:",directory,flush=True)

def main():
    import scipy,soundfile
    from evaluate_guitarset import get_reference_path
    parser=argparse.ArgumentParser()
    parser.add_argument("--full",action="store_true")
    parser.add_argument("--battery",choices=(*RECIPES,"all"),default="N-G")
    parser.add_argument("--keep-checkpoints",action="store_true")
    parser.add_argument("--list-configs",action="store_true")
    args=parser.parse_args()
    stages=tuple(RECIPES) if args.battery=="all" else (args.battery,)
    if args.list_configs:
        for s in stages:
            print(s,*RECIPES[s])
        return
    entries=m1_entries(load_json(MANIFEST_PATH))
    annotations=defaultdict(list)
    if any(s not in ("N-F","N-G") for s in stages):
        for p in DATASET_DIR.rglob("*.jams"):
            annotations[p.stem].append(p)
    paths={}; hashes={}
    for e in entries:
        id=e["id"]; matches=annotations[id]
        if any(s not in ("N-F","N-G") for s in stages):
            if len(matches)!=1:
                raise ValueError(f"Expected one JAMS for {id}, found {len(matches)}")
            paths[id]=matches[0]
        audio=hash_file(DATASET_DIR/e["audio"])
        if audio!=e["sha256"]:
            raise ValueError(f"Audio hash mismatch: {id}")
        hashes[id]=[audio,hash_file(paths[id]) if id in paths else None,hash_file(get_reference_path(e,"performed"))]
    aria_sha=hash_file(Path(inspect.getfile(ARIA)))
    env={"aria":aria_sha,"evaluator":hash_file(BASE/"evaluate_guitarset.py"),"real_evaluator":hash_file(BASE/"evaluate_aria_real.py"),
         "manifest":hash_file(MANIFEST_PATH),"script":hash_file(Path(__file__)),"versions":[librosa.__version__,np.__version__,scipy.__version__,soundfile.__version__]}
    cache_sig=hashlib.sha256(("raw-cqt-v1"+aria_sha+inspect.getsource(raw_features)+librosa.__version__+np.__version__+scipy.__version__+soundfile.__version__).encode()).hexdigest()[:16]
    cache=DATASET_DIR/"ablation"/"raw_features"/cache_sig
    high_cache=cache/"high-l3-v1"; high_cache.mkdir(parents=True,exist_ok=True)
    print("Feature cache:",cache,flush=True)
    for stage in stages:
        run_stage(stage,entries,paths,hashes,env,cache,high_cache,args.keep_checkpoints)

if __name__=="__main__":
    main()
