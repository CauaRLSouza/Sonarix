import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import re
import shutil
import tempfile
import time
import wave
from collections import Counter, defaultdict
from pathlib import Path

VERSION = "1.1-O"
BASE = Path(__file__).resolve().parent
DATA = BASE / "aria_datasets" / "idmt_guitar"
DEFAULT = DATA / "IDMT-SMT-GUITAR_V2" / "dataset4"
NAMES = ("L5-12-A", "NG-01-PERSIST", "NG-02-DISCRIM")
NOTES = "C C# D D# E F F# G G# A A# B".split()
PITCH = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)
MAJ = {"maj", "7", "maj7", "maj6", "9", "maj9", "add9"}
MIN = {"min", "min7", "min6", "min9"}
SUPPORTED = MAJ | MIN | {"dim", "dim7", "hdim7", "aug", "sus2", "sus4"}
ALIASES = {"": "maj", "M": "maj", "m": "min", "M7": "maj7", "m7": "min7",
           "6": "maj6", "m6": "min6", "M9": "maj9", "m9": "min9",
           "m7b5": "hdim7", "min7b5": "hdim7", "ø7": "hdim7", "+": "aug",
           "maj(9)": "add9", "79": "9", "maj79": "maj9",
           "min79": "min9", "min75b": "hdim7", "79b": "7b9",
           "75b": "7b5", "713b": "7b13"}
EXTRA_MAJ = {"11", "13", "maj11", "maj13", "7b9", "7#9", "7b5", "7#5",
             "9b5", "9#5", "7#11", "7b13", "6/9", "add11", "add13",
             "713", "7913", "913", "1113"}
EXTRA_MIN = {"min11", "min13", "m11", "m13", "minadd9", "madd9", "min(add9)", "minmaj79"}
AMBIGUOUS_LABELS = {"GB5"}

def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()

def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)

def pitch(s):
    return NOTES[(PITCH[s[0]] + s.count("#") - s.count("b")) % 12]

def label(s):
    s = s.strip().replace("♯", "#").replace("♭", "b")
    if s.upper() in {"NC", "N", "NO CHORD"}:
        return "N", "N", "N", "N"
    if s in AMBIGUOUS_LABELS:
        return "U", "U", "U", ""
    bass = re.search(r"/([A-G][#b]*)$", s)
    bass_note = pitch(bass[1]) if bass else ""
    if bass:
        s = s[:bass.start()]
    m = re.fullmatch(r"([A-G][#b]*):?(.*)", s)
    if not m:
        return "U", "U", "U", bass_note
    root, q = pitch(m[1]), ALIASES.get(m[2], m[2])
    family = root if q in MAJ | EXTRA_MAJ else root+"m" if q in MIN | EXTRA_MIN else "U"
    return root, q, family, bass_note

def footer(row):
    return bool(re.fullmatch(r"\d+[.,]\d+", ",".join(row)))

def parse(path, duration, repairs=None):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = [[v.strip() for v in r] for r in csv.reader(f) if any(v.strip() for v in r)]
    if len(rows) < 5 or not all(footer(r) for r in rows[-3:]):
        raise ValueError("missing or invalid three-row metadata footer")
    marks = []
    active = ""
    for line_no, row in enumerate(rows[:-3], 1):
        if len(row) != 2:
            raise ValueError("invalid annotation row")
        t = float(row[0])
        m = re.fullmatch(r"\d+\.\d+(?::(.+))?", row[1])
        if not math.isfinite(t) or t < 0 or t > duration + .05:
            raise ValueError(f"invalid beat timestamp at row {line_no}: {t} (audio duration {duration:.6f})")
        if not m:
            m = re.fullmatch(r"\d+\.(?:\d+d)?(?::(.+))?", row[1])
            if not m:
                raise ValueError(f"invalid beat marker at row {line_no}: {row[1]}")
            if repairs is not None:
                repairs.append(dict(row=line_no, time=t, marker=row[1]))
        t = min(t, duration)
        if marks and t <= marks[-1][0]:
            raise ValueError("non-increasing timestamps")
        if m[1]:
            active = m[1].strip()
        marks.append((t, active))
    if len(marks) < 2:
        raise ValueError("too few annotated beats")
    segments = []
    for (a, s), (b, _) in zip(marks, marks[1:]):
        root, q, family, bass = label(s)
        segments.append((a, b, root, q, family, bass, s))
    return segments, marks[0][0], marks[-1][0], marks[-1][1]

def audit(root):
    entries, issues, repaired_markers = [], [], []
    qualities, unknown, per_condition = Counter(), Counter(), Counter()
    totals = Counter()
    wavs = sorted(root.rglob("*.wav"))
    used = set()
    for audio in wavs:
        rel = audio.relative_to(root)
        if audio.parent.name != "audio" or len(rel.parts) != 5:
            issues.append((str(rel), "unexpected audio path"))
            continue
        ref = audio.parent.parent / "annotation" / "chords" / (audio.stem+".csv")
        if not ref.is_file():
            issues.append((str(rel), "missing chord CSV"))
            continue
        used.add(ref)
        try:
            with wave.open(str(audio), "rb") as f:
                duration = f.getnframes()/f.getframerate()
            repairs = []
            segments, start, end, last = parse(ref, duration, repairs)
        except (ValueError, OSError, UnicodeError, wave.Error, EOFError) as e:
            issues.append((str(rel), str(e)))
            continue
        if repairs:
            repaired_markers.append(dict(recording=rel.as_posix(), markers=repairs))
        capture, tempo, genre = rel.parts[:3]
        piece = re.sub(r"_\d+BPM$", "", audio.stem, flags=re.I)
        entries.append(dict(audio=audio, ref=ref, id=rel.as_posix(), capture=capture,
                            tempo=tempo, genre=genre, piece=genre+"/"+piece,
                            duration=duration))
        per_condition[capture] += 1
        totals.update(audio=duration, annotated=end-start, prelude=start, tail=duration-end)
        if label(last)[0] != "N":
            totals["without_final_nc"] += 1
        for a,b,r,q,f,bass,s in segments:
            w = b-a
            if r == "U":
                unknown[s or "(unlabeled)"] += w
            elif r == "N":
                totals["no_chord"] += w
            else:
                totals["root"] += w
                qualities[q] += w
                if q in SUPPORTED:
                    totals["exact"] += w
                if f != "U":
                    totals["family"] += w
    orphan = [str(p.relative_to(root)) for p in sorted(root.rglob("*.csv"))
              if p.parent.name == "chords" and p not in used]
    report = dict(version=VERSION, wav_count=len(wavs), valid_pairs=len(entries),
                  unique_piece_names=len({e["piece"] for e in entries}),
                  conditions=dict(per_condition), seconds=dict(totals),
                  quality_seconds=dict(qualities.most_common()),
                  unknown_label_seconds=dict(unknown.most_common()),
                  unsupported_quality_seconds={k:v for k,v in qualities.items() if k not in SUPPORTED},
                  repaired_beat_markers=repaired_markers,
                  known_ambiguous_labels=sorted(AMBIGUOUS_LABELS),
                  issues=issues, orphan_csv=orphan)
    return entries, report

def merge(segments):
    out = []
    for s in segments:
        if out and out[-1]["chord"] == s["chord"] and abs(out[-1]["end"]-s["start"]) < 1e-6:
            out[-1]["end"] = s["end"]
        else:
            out.append(dict(s))
    return out

def counts(ref, basic, full, transition):
    c = Counter()
    projected = []
    for a,b,r,q,f,_,_ in ref:
        projected.append(dict(start=a, end=b, chord=f))
        for p in full:
            w = min(b,p["end"])-max(a,p["start"])
            if w <= 0:
                continue
            pr,pq,pf,_ = label(p["chord"])
            if r == "N":
                c["nc"] += w
                c["nc_ok"] += w*(pr=="N")
            elif r != "U":
                c["root"] += w
                c["root_ok"] += w*(pr==r)
                if q in SUPPORTED:
                    c["exact"] += w
                    c["exact_ok"] += w*(pr==r and pq==q)
                    t = "triad" if q in {"maj","min"} else "expanded"
                    c[t] += w
                    c[t+"_ok"] += w*(pr==r and pq==q)
        if f not in {"U","N"}:
            for p in basic:
                w = min(b,p["end"])-max(a,p["start"])
                if w > 0:
                    pr,_,pf,_ = label(p["chord"])
                    c["family"] += w
                    c["family_ok"] += w*(pf==f)
                    c["family_root_ok"] += w*(pr==r)
    tr = transition(merge(projected), basic)
    for prefix, d in (("harmonic",tr),("temporal",tr["temporal"])):
        for key in ("expected","predicted","matched"):
            c[prefix+"_"+key] = d[key]
    return dict(c)

def metrics(c):
    def ratio(a,b):
        return 100*c.get(a,0)/c.get(b,0) if c.get(b,0) else None
    def f1(k):
        n = c.get(k+"_expected",0)+c.get(k+"_predicted",0)
        return 200*c.get(k+"_matched",0)/n if n else None
    return dict(chord_accuracy=ratio("family_ok","family"),
                root_accuracy=ratio("family_root_ok","family"),
                extended_root_accuracy=ratio("root_ok","root"),
                exact_chord_accuracy=ratio("exact_ok","exact"),
                exact_chord_accuracy_all_rooted=ratio("exact_ok","root"),
                exact_triad_accuracy=ratio("triad_ok","triad"),
                exact_nontriad_accuracy=ratio("expanded_ok","expanded"),
                exact_coverage_of_root_eligible=ratio("exact","root"),
                family_coverage_of_root_eligible=ratio("family","root"),
                no_chord_accuracy=ratio("nc_ok","nc"),
                transition_f1=f1("harmonic"), temporal_f1=f1("temporal"))

def aggregate(rows):
    output = {}
    for name in NAMES:
        c = Counter()
        for row in rows:
            c.update(row["counts"][name])
        output[name] = dict(metrics=metrics(c), counts=dict(c))
    return output

def main():
    cli = argparse.ArgumentParser()
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--audit", action="store_true")
    mode.add_argument("--full", action="store_true")
    cli.add_argument("--root", type=Path, default=DEFAULT)
    cli.add_argument("--allow-missing", action="store_true")
    cli.add_argument("--keep-checkpoints", action="store_true")
    args = cli.parse_args()
    root = args.root.resolve()
    if not root.is_dir():
        cli.error(f"Dataset not found: {root}")
    entries, report = audit(root)
    out = root.parent.parent / "ablation"
    out.mkdir(parents=True, exist_ok=True)
    write_json(out/"audit.json",report)
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
    print("Audit:",out/"audit.json",flush=True)
    if args.audit:
        return
    unexpected_labels = set(report["unknown_label_seconds"]) - AMBIGUOUS_LABELS
    if not entries or (report["issues"] and not args.allow_missing) or unexpected_labels:
        cli.error("Audit unresolved: inspect audit.json before evaluation")
    import aria_ablation as ng
    import evaluate_aria_real as er
    if ng.VERSION != "5.3-NG" or set(ng.QUALITIES) != SUPPORTED:
        cli.error("Expected frozen ARIA ablation 5.3-NG")
    env = {p:digest(BASE/p) for p in ("aria.py","aria_ablation.py","evaluate_guitarset.py","evaluate_aria_real.py","evaluate_idmt.py")}
    env["dependencies"] = {p:importlib.metadata.version(p) for p in ("numpy","scipy","librosa","soundfile")}
    env["frozen_parameters"] = {"control":ng.CONFIGS[ng.CONTROL],"extension":ng.NG_PARAMETERS}
    print("Hashing inputs for checkpoint integrity...",flush=True)
    for e in entries:
        e["audio_sha256"], e["reference_sha256"] = digest(e["audio"]), digest(e["ref"])
    sig = hashlib.sha256(json.dumps([env,[(e["id"],e["audio_sha256"],e["reference_sha256"]) for e in entries]],sort_keys=True).encode()).hexdigest()[:16]
    folder = out/sig/"full"/"O"
    cp = folder/"checkpoints"
    cp.mkdir(parents=True,exist_ok=True)
    print(VERSION,"|",len(NAMES),"configurations |",len(entries),"recordings",flush=True)
    print("Reports:",folder,flush=True)
    started = time.perf_counter()
    rows = []
    for i,e in enumerate(entries,1):
        p = cp/(hashlib.sha256(e["id"].encode()).hexdigest()+".json")
        if p.exists():
            row = json.loads(p.read_text(encoding="utf-8"))
            rows.append(row)
            print(f"[{i}/{len(entries)}] {e['id']} | resumed",flush=True)
            continue
        with tempfile.TemporaryDirectory(prefix="aria_idmt_") as td:
            scratch = Path(td)
            a = ng.analyzer_instance()
            raw = ng.raw_features(ng.ARIA(ng.BASE),e["audio"],scratch/"raw.npz")
            if abs(float(raw[2])-e["duration"]) > .05:
                raise ValueError("Audio duration mismatch: "+e["id"])
            pred,_,full = ng.ng_predictions(a,raw,e["audio"],scratch,e["audio_sha256"])
        ref,_,_,_ = parse(e["ref"],e["duration"])
        result = {}
        for n in NAMES:
            result[n] = counts(ref,pred[n],full[n],er.evaluate_transitions)
            c = result[n]
            expected = sum(b-a for a,b,r,q,_,_,_ in ref if r not in {"N","U"})
            if abs(c.get("root",0)-expected) > .05:
                raise ValueError("Incomplete prediction coverage: "+e["id"])
        row = {k:e[k] for k in ("id","capture","tempo","genre","piece")}
        row["counts"] = result
        write_json(p,row)
        rows.append(row)
        print(f"[{i}/{len(entries)}] {e['id']}",flush=True)
    grouped = {}
    for key in ("capture","genre","tempo"):
        groups = defaultdict(list)
        for row in rows:
            groups[row[key]].append(row)
        grouped[key] = {k:aggregate(v) for k,v in sorted(groups.items())}
    final = dict(version=VERSION, signature=sig, environment=env, audit=report,
                 overall=aggregate(rows), grouped=grouped,
                 elapsed_seconds=round(time.perf_counter()-started,2))
    write_json(folder/"ablation.json",final)
    with (folder/"per_recording.csv").open("w",encoding="utf-8-sig",newline="") as f:
        keys = ["id","capture","tempo","genre","piece","configuration"]
        writer = csv.DictWriter(f,fieldnames=keys+list(metrics({})))
        writer.writeheader()
        for row in rows:
            for n in NAMES:
                writer.writerow({**{k:row[k] for k in keys[:-1]},"configuration":n,**metrics(row["counts"][n])})
    for n,v in final["overall"].items():
        print(n," | ".join(f"{k}: {x:.4f}" if x is not None else f"{k}: N/A" for k,x in v["metrics"].items()))
    if not args.keep_checkpoints:
        shutil.rmtree(cp)
    print("Report bytes:",(folder/"ablation.json").stat().st_size)
    print("Reports:",folder)

if __name__ == "__main__":
    main()
