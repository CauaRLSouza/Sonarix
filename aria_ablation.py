import argparse
import contextlib
import csv
import hashlib
import importlib.metadata as md
import inspect
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

VERSION = "7.0-QA"
BASE = Path(__file__).resolve().parent
CONTROL = "L5-12-A"
ENGINES = ("basicpitch", "deepchroma", "chordino")
RECIPES = {
    "basicpitch": ("QA-BP-CHROMA", "QA-BP-BASS", "QA-BP-BOTH"),
    "deepchroma": ("QA-DC-CHROMA",),
    "chordino": ("QA-CHORDINO",),
}
METRICS = ("chord_accuracy", "root_accuracy", "extended_root_accuracy", "transition_f1", "temporal_f1")
PREFIX = "QA_RESULT "

def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()

def signature(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]

def emit(obj):
    print(PREFIX + json.dumps(obj, allow_nan=False), flush=True)

def worker(engine):
    with contextlib.redirect_stdout(sys.stderr):
        if engine == "basicpitch":
            from basic_pitch import ICASSP_2022_MODEL_PATH
            from basic_pitch.inference import Model, predict
            model = Model(ICASSP_2022_MODEL_PATH)
            p = Path(ICASSP_2022_MODEL_PATH)
            files = [p] if p.is_file() else sorted(x for x in p.rglob("*") if x.is_file())
            info = {"package": md.version("basic-pitch"), "model_files": {x.name: digest(x) for x in files}}
            def extract(path):
                _, _, notes = predict(path, model)
                return {"notes": [[float(a), float(b), int(p), float(v)] for a,b,p,v,*_ in notes]}
        elif engine == "deepchroma":
            import collections
            import collections.abc
            if not hasattr(collections, "MutableSequence"):
                collections.MutableSequence = collections.abc.MutableSequence
            from madmom.audio.chroma import DeepChromaProcessor
            from madmom.models import CHROMA_DNN
            model = DeepChromaProcessor()
            info = {"package": md.version("madmom"), "fps": 10, "model_files": {Path(x).name: digest(x) for x in CHROMA_DNN}}
            def extract(path):
                return {"chroma": model(path).tolist(), "fps": 10}
        else:
            raise ValueError(engine)
        info["python"] = sys.version
        info["dependencies"] = {x: md.version(x) for x in ("numpy", "scipy")}
    emit({"ready": info})
    for line in sys.stdin:
        req = json.loads(line)
        if req.get("stop"):
            break
        try:
            with contextlib.redirect_stdout(sys.stderr):
                result = extract(req["audio"])
            emit({"result": result})
        except Exception as e:
            emit({"error": f"{type(e).__name__}: {e}"})

class Worker:
    def __init__(self, python, engine):
        self.engine = engine
        self.p = subprocess.Popen([str(python), "-u", str(Path(__file__).resolve()), "--worker", engine],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8")
        try:
            self.info = self.read()["ready"]
        except Exception:
            self.close()
            raise
    def read(self):
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError(f"{self.engine} worker ended; inspect dependency error above.")
            if line.startswith(PREFIX):
                result = json.loads(line[len(PREFIX):])
                if "error" in result:
                    raise RuntimeError(f"{self.engine}: {result['error']}")
                return result
            print(line.rstrip(), file=sys.stderr)
    def predict(self, audio):
        self.p.stdin.write(json.dumps({"audio": str(audio.resolve())})+"\n")
        self.p.stdin.flush()
        return self.read()["result"]
    def close(self):
        if self.p.poll() is None:
            try:
                self.p.stdin.write('{"stop":true}\n')
                self.p.stdin.flush()
                self.p.wait(timeout=10)
            except (OSError, subprocess.TimeoutExpired):
                self.p.kill()
                self.p.wait()
        self.p.stdin.close()
        self.p.stdout.close()

def chordino_info(exe):
    exe = shutil.which(str(exe)) or str(exe)
    p = subprocess.run([exe, "-l"], capture_output=True, text=True, encoding="utf-8", errors="replace", check=True)
    plugin = "vamp:nnls-chroma:chordino:simplechord"
    if plugin not in p.stdout+p.stderr:
        raise RuntimeError("Chordino Vamp plugin not found. Run sonic-annotator -l and install matching architecture.")
    binary = shutil.which(exe) or exe
    return exe, {"binary_sha256": digest(binary), "plugin": plugin,
                 "plugin_listing": signature(p.stdout+p.stderr), "vamp_path": os.environ.get("VAMP_PATH", "default"),
                 "plugin_version_unverified": True}

def chordino_extract(exe, audio, duration, idmt):
    p = subprocess.run([exe, "-d", "vamp:nnls-chroma:chordino:simplechord", str(audio.resolve()),
                        "-w", "csv", "--csv-stdout", "--csv-omit-filenames"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", check=True)
    points = {}
    unsupported = Counter()
    for row in csv.reader(p.stdout.splitlines()):
        if not row:
            continue
        if len(row) not in (2, 3):
            raise ValueError(f"Unexpected Chordino CSV: {row!r}")
        t = float(row[0])
        if not 0 <= t <= duration+.05:
            raise ValueError(f"Invalid Chordino time: {t}")
        root, q, family, _ = idmt.label(row[-1].strip())
        if family == "U":
            unsupported[row[-1]] += 1
            family = "N"
        points[min(t, duration)] = family
    if not points:
        raise ValueError("Chordino produced no timestamps")
    points.setdefault(0., "N")
    points[duration] = "N"
    times = sorted(points)
    return [{"start": a, "end": b, "chord": points[a]} for a,b in zip(times,times[1:]) if b>a], dict(unsupported)

def event_roll(events, times):
    import numpy as np
    roll = np.zeros((128,len(times)), dtype=np.float64)
    for start,end,pitch,confidence in events:
        if not np.isfinite([start,end,pitch,confidence]).all() or end<start or not 0<=pitch<128:
            raise ValueError("Invalid Basic Pitch event")
        l,r = np.searchsorted(times, [start,end], side="left")
        roll[int(pitch),l:r] = np.maximum(roll[int(pitch),l:r], 1.)
    return roll

def align_chroma(result, times):
    import numpy as np
    x = np.asarray(result["chroma"], dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 12 or not len(x) or not np.isfinite(x).all() or x.min() < -1e-6:
        raise ValueError("Expected finite nonnegative Deep Chroma (frames,12)")
    t = np.arange(len(x))/float(result["fps"])
    if abs(t[-1]-times[-1]) > .35:
        raise ValueError("Deep Chroma duration mismatch")
    return np.stack([np.interp(times,t,v) for v in x.T])

def combine(items):
    c = Counter()
    for item in items:
        c.update(item)
    return dict(c)

def classify(ng, a, c, b, energy, duration):
    return ng.m2_control(ng.m2_prepare_expert(a,(c,b,energy,duration)))

def full_labels(ng, prediction):
    return [{**s, "chord": ng.canonical_chord(s["chord"]) or "N"} for s in prediction]

def idmt_pair(idmt, ref, base, other):
    recovered = regressed = 0.
    for a,b,r,q,f,_,_ in ref:
        if f in ("U","N"):
            continue
        for x in base:
            l,h = max(a,x["start"]),min(b,x["end"])
            if h<=l:
                continue
            for y in other:
                w = min(h,y["end"])-max(l,y["start"])
                if w<=0:
                    continue
                bx,oy = idmt.label(x["chord"])[2],idmt.label(y["chord"])[2]
                recovered += w*(bx!=f and oy==f)
                regressed += w*(bx==f and oy!=f)
    return {"recovered_seconds": recovered, "regressed_seconds": regressed}

def summary(rows, names, metric, pitch_metric):
    out = {}
    for name in names:
        c = combine(r["counts"][name] for r in rows)
        out[name] = {"metrics": metric(c), "counts": c,
                     "paired_seconds": combine(r["paired"][name] for r in rows)}
    base = out[CONTROL]["metrics"]
    for item in out.values():
        item["delta_pp"] = {k: item["metrics"][k]-base[k] if item["metrics"][k] is not None and base[k] is not None else None for k in METRICS}
    notes = {n: pitch_metric(combine(r["notes"][n] for r in rows)) for n in rows[0]["notes"]}
    return {"recordings": len(rows), "results": out, "note_metrics": notes}

def run_dataset(args, ng, idmt, er, workers, chordino, env, dataset):
    import numpy as np
    from evaluate_guitarset import get_reference_path
    from collections import defaultdict
    names = (CONTROL, *(n for e in args.engines for n in RECIPES[e]))
    if dataset == "guitarset":
        entries = ng.m1_entries(ng.load_json(ng.MANIFEST_PATH))
        jams = defaultdict(list)
        for p in ng.DATASET_DIR.rglob("*.jams"):
            jams[p.stem].append(p)
        for e in entries:
            e["audio_path"] = ng.DATASET_DIR/e["audio"]
            e["ref_path"] = get_reference_path(e,"performed")
            if len(jams[e["id"]]) != 1:
                raise ValueError(f"Expected one JAMS for {e['id']}")
            e["jams_path"] = jams[e["id"]][0]
            e["group"] = "development_00_03" if e["player"] in ng.PARTITIONS["development_00_03"] else "former_holdout_04_05"
            e["style_group"] = e["style"]
        metric = ng.harmony_metrics
        root = ng.DATASET_DIR/"ablation"
    else:
        entries,audit = idmt.audit(args.idmt_root)
        if not entries or set(audit["unknown_label_seconds"])-idmt.AMBIGUOUS_LABELS:
            raise ValueError("IDMT audit unresolved")
        known_issues = {"acoustic_pickup/fast/rock_blues/audio/rock_3_115BPM.wav",
                        "Career SG/fast/rock_blues/audio/rock_1_120BPM.wav"}
        current_issues = {str(x[0]).replace("\\","/") for x in audit["issues"]}
        if current_issues and (not args.allow_missing or not current_issues <= known_issues):
            raise ValueError(f"IDMT audit: {audit['issues']}; only previously reviewed exclusions may use --allow-missing")
        for e in entries:
            e["audio_path"],e["ref_path"] = e["audio"],e["ref"]
            e["group"] = "external_IDMT_previously_evaluated"
            e["style_group"] = e["genre"]
        metric = lambda counts: {k:idmt.metrics(counts)[k] for k in METRICS}
        root = args.idmt_root.parent.parent/"ablation"
    if args.smoke:
        entries = entries[:1]
    inputs = []
    for e in entries:
        sha = digest(e["audio_path"])
        if dataset=="guitarset" and sha!=e["sha256"]:
            raise ValueError(f"Audio hash mismatch: {e['id']}")
        e["sha"] = sha
        inputs.append([e["id"],sha,digest(e["ref_path"]),digest(e["jams_path"]) if dataset=="guitarset" else None])
    sig = signature([env, dataset, args.engines, args.smoke, inputs])
    folder = root/sig/("smoke" if args.smoke else "full")/"Q-A"
    cp = folder/"checkpoints"
    cp.mkdir(parents=True,exist_ok=True)
    cache_sig = hashlib.sha256(("raw-cqt-v1"+env["aria.py"]+inspect.getsource(ng.raw_features)+"".join(env["core_versions"])).encode()).hexdigest()[:16]
    cache = ng.DATASET_DIR/"ablation"/"raw_features"/cache_sig if dataset=="guitarset" else folder/"temporary_features"
    high = cache/"high-l3-v1"
    high.mkdir(parents=True,exist_ok=True)
    rows = []
    start = time.perf_counter()
    print(f"{VERSION} | {dataset} | {len(names)} configurations | {len(entries)} recordings")
    print("Reports:",folder,flush=True)
    for i,e in enumerate(entries,1):
        path = cp/(signature(e["id"])+".json")
        if path.exists():
            row = ng.load_json(path)
            if row.get("signature")==sig and set(row["counts"])==set(names):
                rows.append(row)
                print(f"[{i}/{len(entries)}] {e['id']} | resumed",flush=True)
                continue
        a = ng.analyzer_instance()
        audio,sha = e["audio_path"],e["sha"]
        raw = ng.raw_features(ng.ARIA(ng.BASE),audio,cache/(sha+".npz"))
        duration = float(raw[2])
        if abs(duration-float(e["duration"]))>.05:
            raise ValueError(f"Duration mismatch: {e['id']}")
        ac = {}
        c,b,energy,_ = ng.l3_features(a,raw,ac,audio,high,sha)[:4]
        times = np.arange(c.shape[1])*a.hop_length/a.sample_rate
        pred = {CONTROL: classify(ng,a,c,b,energy,duration)}
        notes, diagnostics = {}, {}
        if dataset=="guitarset":
            truth,_ = ng.note_roll(e["jams_path"],len(times),a.sample_rate/a.hop_length)
            nnls = ng.high_cached_activations(a,raw,ac,audio,high,sha)[16:65]
            notes["NNLS-HIGH"] = ng.pitch_counts(ng.active_notes(nnls,energy,a.silence_db),truth)
        if "basicpitch" in workers:
            roll = event_roll(workers["basicpitch"].predict(audio)["notes"],times)
            pc,pb = ng.features_from_roll(roll,True)
            for name,ch,ba in zip(RECIPES["basicpitch"],(pc,c,pc),(b,pb,pb)):
                pred[name] = classify(ng,a,ch,ba,energy,duration)
            diagnostics["basicpitch_empty_frames"] = int((~roll.any(axis=0)).sum())
            if dataset=="guitarset":
                notes["BASIC-PITCH"] = ng.pitch_counts(roll,truth)
        if "deepchroma" in workers:
            dc = ng.norm_columns(align_chroma(workers["deepchroma"].predict(audio),times))
            pred["QA-DC-CHROMA"] = classify(ng,a,dc,b,energy,duration)
        if chordino:
            p,unsupported = chordino_extract(chordino,audio,duration,idmt)
            pred["QA-CHORDINO"] = ng.validate_segments(p,duration)
            diagnostics["chordino_unprojectable_labels"] = unsupported
        if dataset=="guitarset":
            reference,expected = ng.load_guitarset_reference(e,"performed")
            counts = {n: ng.compact_eval(e,p,duration)[0] for n,p in pred.items()}
            paired = {n: ng.paired_counts(expected,pred[CONTROL],p,float(reference["duration"])) for n,p in pred.items()}
        else:
            reference,_,_,_ = idmt.parse(e["ref_path"],e["duration"])
            counts = {n: idmt.counts(reference,p,full_labels(ng,p),er.evaluate_transitions) for n,p in pred.items()}
            eligible = sum(b-a for a,b,r,q,f,_,_ in reference if f not in ("U","N"))
            if abs(counts[CONTROL].get("family",0)-eligible)>.05:
                raise ValueError(f"IDMT reference coverage mismatch: {e['id']}")
            paired = {n: idmt_pair(idmt,reference,pred[CONTROL],p) for n,p in pred.items()}
        denom,correct = ("harmonic","chord_correct") if dataset=="guitarset" else ("family","family_ok")
        for n in names:
            if abs(counts[n].get(denom,0)-counts[CONTROL].get(denom,0))>.01:
                raise ValueError(f"Evaluation coverage mismatch: {e['id']} {n}")
            diff = counts[n].get(correct,0)-counts[CONTROL].get(correct,0)
            pair = paired[n]
            if abs(diff-pair["recovered_seconds"]+pair["regressed_seconds"])>.02:
                raise ValueError(f"Paired count mismatch: {e['id']} {n}")
        row = {"signature":sig,"id":e["id"],"group":e["group"],"style":e["style_group"],
               "capture":e.get("capture",""),"piece":e.get("piece",""),"counts":counts,"paired":paired,
               "notes":notes,"diagnostics":diagnostics}
        ng.compact_save(path,row)
        rows.append(row)
        if dataset=="idmt":
            shutil.rmtree(cache)
            high.mkdir(parents=True,exist_ok=True)
        print(f"[{i}/{len(entries)}] {e['id']}",flush=True)
    groups = {}
    for key in ("group","style","capture"):
        groups[key] = {v:summary([r for r in rows if r[key]==v],names,metric,ng.pitch_metrics) for v in sorted({r[key] for r in rows}) if v}
    overall = summary(rows,names,metric,ng.pitch_metrics)
    reproduction = {}
    if not args.smoke and dataset=="guitarset":
        for k,g in groups["group"].items():
            assert k in ng.BASE_HISTORY
            reproduction[k] = all(abs(g["results"][CONTROL]["metrics"][m]-value)<.01 for m,value in zip(METRICS,ng.BASE_HISTORY[k]))
    if dataset=="idmt":
        audit_brief = {"valid_pairs": audit["valid_pairs"],"issues":audit["issues"],"unknown_label_seconds":audit["unknown_label_seconds"]}
    else:
        audit_brief = {}
    report = {"version":VERSION,"signature":sig,"dataset":dataset,"smoke":args.smoke,"engines":args.engines,
              "environment":env,"audit":audit_brief,"overall":overall,"groups":groups,
              "control_reproduction":reproduction,"elapsed_seconds":round(time.perf_counter()-start,2),
              "warning":"Basic Pitch used GuitarSet in development; GuitarSet is not independent of that model. IDMT is previously evaluated, not a sealed holdout. Chordino is projected to major/minor; exact extensions not compared.",
              "chordino_unsupported_labels": combine(r["diagnostics"].get("chordino_unprojectable_labels",{}) for r in rows)}
    ng.compact_save(folder/"ablation.json",report)
    with (folder/"per_recording.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.writer(f)
        writer.writerow(["id","group","style","capture","piece","config",*METRICS,"recovered_seconds","regressed_seconds"])
        for r in rows:
            for n in names:
                m=metric(r["counts"][n]); pair=r["paired"][n]
                writer.writerow([r[k] for k in ("id","group","style","capture","piece")]+[n]+[m[k] for k in METRICS]+[pair["recovered_seconds"],pair["regressed_seconds"]])
    for k,g in groups["group"].items():
        print("\n"+k)
        for n,item in g["results"].items():
            print(n," | ".join(f"{m}: {ng.show(item['metrics'][m])}" for m in METRICS),
                  f"| delta chord: {ng.show(item['delta_pp']['chord_accuracy'])} pp")
        for n,m in g["note_metrics"].items():
            print(n,"notes:"," | ".join(f"{k}: {ng.show(v)}" for k,v in m.items()))
    print("Control reproduction:",reproduction)
    print("Report bytes:",(folder/"ablation.json").stat().st_size)
    print("Reports:",folder,flush=True)
    if reproduction and not all(reproduction.values()):
        raise RuntimeError("Control mismatch; do not interpret comparisons. Checkpoints retained.")
    if not args.keep_checkpoints:
        shutil.rmtree(cp)
    if dataset=="idmt" and cache.exists():
        shutil.rmtree(cache)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--worker",choices=ENGINES,help=argparse.SUPPRESS)
    parser.add_argument("--full",action="store_true")
    parser.add_argument("--doctor",action="store_true")
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--dataset",choices=("both","guitarset","idmt"),default="both")
    parser.add_argument("--engines",nargs="+",choices=ENGINES,default=list(ENGINES))
    parser.add_argument("--bp-python",default=str(BASE/".venv_aria_bp"/"Scripts"/"python.exe") if os.name=="nt" else sys.executable)
    parser.add_argument("--dc-python",default=str(BASE/".venv_aria_dc"/"Scripts"/"python.exe") if os.name=="nt" else sys.executable)
    parser.add_argument("--sonic-annotator",default="sonic-annotator")
    parser.add_argument("--idmt-root",type=Path,default=BASE/"aria_datasets"/"idmt_guitar"/"IDMT-SMT-GUITAR_V2"/"dataset4")
    parser.add_argument("--allow-missing",action="store_true")
    parser.add_argument("--keep-checkpoints",action="store_true")
    args=parser.parse_args()
    if args.worker:
        worker(args.worker); return
    if sum([args.full,args.doctor,args.smoke])!=1:
        parser.error("Choose --full, --doctor or --smoke")
    args.engines=list(dict.fromkeys(args.engines))
    workers={}; chordino=None
    try:
        info={}
        for n in args.engines:
            if n=="chordino":
                chordino,info[n]=chordino_info(args.sonic_annotator)
            else:
                workers[n]=Worker(args.bp_python if n=="basicpitch" else args.dc_python,n)
                info[n]=workers[n].info
            print(f"{n}: READY",flush=True)
        import aria_ablation_core as ng
        import evaluate_idmt as idmt
        import evaluate_aria_real as er
        import scipy
        import soundfile
        import numpy as np
        if ng.VERSION!="5.3-NG" or idmt.VERSION!="1.1-O":
            raise RuntimeError(f"Expected core 5.3-NG and IDMT evaluator 1.1-O; found {ng.VERSION}, {idmt.VERSION}")
        env={p:digest(BASE/p) for p in ("aria.py","aria_ablation_core.py","evaluate_guitarset.py","evaluate_aria_real.py","evaluate_idmt.py")}
        env["script"]=digest(__file__)
        env["core_versions"]=[ng.librosa.__version__,np.__version__,scipy.__version__,soundfile.__version__]
        env["engines"]=info
        env["control"]=ng.CONFIGS[CONTROL]
        if args.doctor:
            print(json.dumps(env,indent=2,default=str)); print("Q-A preflight OK"); return
        if args.dataset in ("both","guitarset"):
            run_dataset(args,ng,idmt,er,workers,chordino,env,"guitarset")
        if args.dataset in ("both","idmt"):
            run_dataset(args,ng,idmt,er,workers,chordino,env,"idmt")
    finally:
        for w in workers.values():
            w.close()

if __name__=="__main__":
    main()
