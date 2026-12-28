import argparse
import contextlib
import csv
import hashlib
import importlib.metadata as md
import inspect
import io
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

VERSION = "7.3-QD"
BASE = Path(__file__).resolve().parent
CONTROL = "QB-02-BASS25"
ENGINES = ("basicpitch", "deepchroma", "chordino")
RECIPES = {"basicpitch": ("QA-BP-CHROMA", "QA-BP-BASS", "QA-BP-BOTH"),
           "deepchroma": ("QA-DC-CHROMA",), "chordino": ("QA-CHORDINO",)}
METRICS = ("chord_accuracy", "root_accuracy", "extended_root_accuracy", "transition_f1", "temporal_f1")
PREFIX = "QA_RESULT "
DC = "QA-DC-CHROMA"
BP = RECIPES["basicpitch"]
CH = "QA-CHORDINO"
BOTH = "QB-03-BOTH25"
STABLE = "QB-06-STABLE-VOTE"
QC04 = "QC-04-EXT-BASE"
QC05 = "QC-05-EXT-SELECTIVE"
FROZEN = (DC, CONTROL, BOTH, STABLE, QC04, QC05)
QC_NEW = ("QC-01-CANDIDATES", "QC-02-TOP3", "QC-03-SELECTIVE")
NEW = ("QD-01-BOUNDARY", "QD-02-ONSET", "QD-03-RECOVERY")
TEMPORAL = {"radius": .30, "min_segment": .18, "min_gain": .018, "shift_penalty": .08, "onset_radius": .075, "onset_bonus": .06, "recovery_min_duration": .48, "recovery_margin": .14, "recovery_max_fraction": .55}
EXACT_HISTORY = {"development_00_03": {QC04:74.2412,QC05:74.1426}, "former_holdout_04_05": {QC04:62.1965,QC05:62.0875}, "external_IDMT_previously_evaluated": {QC04:67.2120,QC05:67.3801}}
PARAMS = {"candidate_overlap": .20, "root_candidates": 3, "dc_weight": .65,
          "bp_weight": .35, "bass_bonus": .10, "baseline_bonus": .06,
          "expert_support_bonus": .05, "switch_margin": .04,
          "selective_dc_tolerance": .025, "selective_bp_gain": .04,
          "extension_joint_min": .35, "extension_dc_relative_min": .18,
          "extension_competitor_margin": .08, "extension_complexity_penalty": .08}
HISTORY = {
 "development_00_03": {
 DC:(86.0443,88.3755,85.1201,66.6304,77.2999),
 CONTROL:(87.6947,90.0807,86.6700,69.0789,77.8509),
 BOTH:(87.5662,89.7999,86.3041,68.5528,78.2372),
 STABLE:(87.3334,88.7843,85.3472,64.6872,75.7158)},
 "former_holdout_04_05":{
 DC:(79.0893,81.3864,74.4177,53.7255,70.1961),
 CONTROL:(80.4778,82.9112,75.9520,55.6098,70.2439),
 BOTH:(80.3801,82.6891,75.9033,54.8638,70.6226),
 STABLE:(78.2859,80.3276,73.4698,49.7217,67.1614)},
 "external_IDMT_previously_evaluated":{
 DC:(82.0245,84.6048,83.8149,43.5128,64.5190),
 CONTROL:(82.2960,84.8762,84.0372,43.9880,64.7567),
 BOTH:(82.3584,84.8774,84.0985,43.9755,64.9037),
 STABLE:(82.6883,85.0207,84.2141,44.1532,65.2960)}}
HISTORY["development_00_03"][QC05]=(87.8049,90.1004,86.5725,69.4505,77.9121)
HISTORY["former_holdout_04_05"][QC05]=(80.2667,82.5596,75.5186,55.4146,70.2439)
HISTORY["external_IDMT_previously_evaluated"][QC05]=(82.4612, None,None,None,None)
FROZEN_ENV = {'aria.py': '9ab110b61baa93c956de8073d522f354d41f49dfd43c6412474289a4d4feae4f',
 'aria_ablation_core.py': 'd54662392b655ffcac229cd8296992254b88a7910b5c750bdec1cbf2aa766d29',
 'evaluate_guitarset.py': '292575d7f78f528c4901513d898ef9a0f3b8540f9fb1d2634c373e93ecd2c695',
 'evaluate_aria_real.py': '41494480a4d35cc7b442fc9c7f28e1bc3d35b8dbc2feda91f5de9e5a26f86756',
 'evaluate_idmt.py': 'c3f5eaf222090fe61ccc4f2a7810c529d4a11e0d025ac3537b1face14a6afece',
 'core_versions': ['1.1.0', '2.5.5', '1.18.1', '0.14.0']}
FROZEN_ENGINES = {'basicpitch': {'package': '0.4.0',
                'model_files': {'nmp.onnx': '2c3c1d144bfa61ad236e92e169c13535c880469a12a047d4e73451f2c059a0ec'},
                'python': '3.10.11 (tags/v3.10.11:7d4cc5a, Apr  5 2023, 00:38:17) [MSC v.1929 64 bit (AMD64)]',
                'dependencies': {'numpy': '2.2.6', 'scipy': '1.15.3'}},
 'deepchroma': {'package': '0.16.1',
                'fps': 10,
                'model_files': {'chroma_dnn.pkl': 'd91aff59113ec6b85de9c9b1aafb065ed0c756072284cebc61564237e901ca94'},
                'python': '3.10.11 (tags/v3.10.11:7d4cc5a, Apr  5 2023, 00:38:17) [MSC v.1929 64 bit (AMD64)]',
                'dependencies': {'numpy': '1.23.5', 'scipy': '1.10.1'}},
 'chordino': {'binary_sha256': 'be457f578a069ff432d61d73ae93b3eb519b9daf3b4341520aca6df632b18227',
              'plugin': 'vamp:nnls-chroma:chordino:simplechord',
              'plugin_listing': '6a0a184b29d522cd',
              'vamp_path': 'default',
              'plugin_version_unverified': True}}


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
        logs=io.StringIO()
        try:
            with contextlib.redirect_stdout(logs), contextlib.redirect_stderr(logs):
                result = extract(req["audio"])
            emit({"result": result})
        except Exception as e:
            emit({"error": f"{type(e).__name__}: {e} | {logs.getvalue()[-1500:]}"})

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
                        "-w", "csv", "--csv-stdout"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    if p.returncode:
        raise RuntimeError(f"Chordino exited {p.returncode}: {p.stderr[-4000:]}")
    points = {}
    unsupported = Counter()
    for row in csv.reader(p.stdout.splitlines()):
        if not row:
            continue
        if len(row) != 3:
            raise ValueError(f"Unexpected Chordino CSV: {row!r}")
        t = float(row[1])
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

def mixed(ng, base, other, weight, norm=2):
    import numpy as np
    live = np.linalg.norm(other, axis=0)>1e-12
    w = np.asarray(weight)*live
    return ng.norm_columns((1-w)*base+w*other,norm=norm)

def vote(ng, pred, duration, stable=False):
    streams = [pred[DC],pred[BP[0]],pred[CH],pred[BP[2]]]
    cuts = ng.m1_boundaries(duration,*streams)
    mid = [(x+y)/2 for x,y in zip(cuts,cuts[1:])]
    d,b,h,s = [ng.label_values(p,mid,"N") for p in streams]
    out = []
    for a,z,x,y,c,t in zip(cuts,cuts[1:],d,b,h,s):
        label = y if x!="N" and y!="N" and y==c and (not stable or y==t) else x
        if out and out[-1]["chord"]==label:
            out[-1]["end"]=z
        elif z>a:
            out.append({"start":a,"end":z,"chord":label})
    return ng.validate_segments(out,duration)

def frozen_predictions(ng,a,b,dc,pc,pb,energy,duration,chordino_pred):
    p={DC:classify(ng,a,dc,b,energy,duration),
       BP[0]:classify(ng,a,pc,b,energy,duration),
       BP[2]:classify(ng,a,pc,pb,energy,duration), CH:chordino_pred}
    bm=mixed(ng,b,pb,.25,norm=1)
    p[CONTROL]=classify(ng,a,dc,bm,energy,duration)
    p[BOTH]=classify(ng,a,mixed(ng,dc,pc,.25),bm,energy,duration)
    p[STABLE]=vote(ng,p,duration,True)
    return p

def rerank(ng,pred,dc,pc,pb,b,times,duration):
    import numpy as np
    names=tuple(ng.M1_CHORDS)
    index={n:i for i,n in enumerate(names)}
    templates=np.zeros((24,12))
    for i in range(24):
        templates[i,(i//2+np.array([0,3 if i%2 else 4,7]))%12]=1/np.sqrt(3)
    outputs={n:[] for n in QC_NEW}
    source=[pred[n] for n in (DC,BOTH,STABLE,BP[0],BP[2],CH)]
    def unit(x):
        return x/max(float(np.linalg.norm(x)),1e-12)
    for seg in pred[CONTROL]:
        l,z,label=seg["start"],seg["end"],seg["chord"]
        frames=(times>=l)&(times<z)
        result=[label]*3
        if label in index and frames.any():
            base=index[label]
            d=unit(dc[:,frames].mean(axis=1))
            p=unit(pc[:,frames].mean(axis=1))
            low=.75*b[:,frames].mean(axis=1)+.25*pb[:,frames].mean(axis=1)
            low/=max(float(low.sum()),1e-12)
            sd,sp=templates@d,templates@p
            has_bp=bool(np.any(p))
            if np.any(d) or has_bp:
                acoustic=PARAMS["dc_weight"]*sd+PARAMS["bp_weight"]*sp if has_bp and np.any(d) else sd if np.any(d) else sp
                score=acoustic+PARAMS["bass_bonus"]*np.repeat(low,2)
                support=np.zeros(24)
                candidates={base}
                for stream in source:
                    for x in stream:
                        if x["start"]>=z: break
                        if x["chord"] not in index: continue
                        overlap=max(0.,min(z,x["end"])-max(l,x["start"]))/(z-l)
                        j=index[x["chord"]]
                        support[j]+=overlap/len(source)
                        if overlap>=PARAMS["candidate_overlap"]: candidates.add(j)
                rank=score+PARAMS["expert_support_bonus"]*support
                rank[base]+=PARAMS["baseline_bonus"]
                roots=np.argsort(-score.reshape(12,2).max(axis=1),kind="stable")[:PARAMS["root_candidates"]]
                broad=candidates|{2*int(r)+q for r in roots for q in (0,1)}
                def choose(pool):
                    best=max(sorted(pool),key=lambda i:float(rank[i]))
                    return best if rank[best]-rank[base]>=PARAMS["switch_margin"] else base
                narrow,wide=choose(candidates),choose(broad)
                selective=wide if has_bp and sd[wide]>=sd[base]-PARAMS["selective_dc_tolerance"] and sp[wide]-sp[base]>=PARAMS["selective_bp_gain"] else base
                result=[names[narrow],names[wide],names[selective]]
        for name,value in zip(outputs,result):
            outputs[name].append({**seg,"chord":value})
    return {n:ng.validate_segments(p,duration) for n,p in outputs.items()}

def temporal_predictions(ng, source, dc, pc, pb, bass, events, times, duration):
    import numpy as np
    names=tuple(ng.M1_CHORDS)
    index={n:i for i,n in enumerate(names)}
    times=np.asarray(times,dtype=float)
    if not len(times) or not np.isfinite(times).all() or np.any(np.diff(times)<=0):
        raise ValueError("Invalid temporal frame grid")
    tstep=float(np.median(np.diff(times))) if len(times)>1 else .01
    templates=np.zeros((24,12))
    for i in range(24):
        templates[i,(i//2+np.array([0,3 if i%2 else 4,7]))%12]=1/np.sqrt(3)
    def unit(x):
        return x/np.maximum(np.linalg.norm(x,axis=0,keepdims=True),1e-12)
    d,p=templates@unit(dc),templates@unit(pc)
    low=.75*bass+.25*pb
    low=low/np.maximum(low.sum(axis=0,keepdims=True),1e-12)
    active=(np.linalg.norm(pc,axis=0)>1e-12)
    score=(1-.35*active)*d+.35*active*p+.10*np.repeat(low,2,axis=0)
    cumulative=np.pad(np.cumsum(score,axis=1),((0,0),(1,0)))
    onsets=np.array([float(x[0]) for x in events if float(x[3])>=.3 and float(x[1])-float(x[0])>=.08])
    onset_pc=np.array([int(x[2])%12 for x in events if float(x[3])>=.3 and float(x[1])-float(x[0])>=.08],dtype=int)
    def merge(stream):
        out=[]
        for seg in stream:
            seg={**seg}
            if out and out[-1]["chord"]==seg["chord"] and abs(out[-1]["end"]-seg["start"])<1e-6:
                out[-1]["end"]=seg["end"]
            else:
                out.append(seg)
        return out
    original=merge(source)
    def onset_support(t,left,right):
        if not len(onsets): return 0.
        useful=(templates[right,onset_pc]>0)&(templates[left,onset_pc]==0)
        distance=np.abs(onsets-t)
        return float(np.max(np.where(useful,np.maximum(0.,1-distance/TEMPORAL["onset_radius"]),0.)))
    def refine(use_onsets):
        out=[{**x} for x in original]
        changes=Counter()
        for i in range(1,len(out)):
            left,right=out[i-1],out[i]
            if left["chord"] not in index or right["chord"] not in index or abs(left["end"]-right["start"])>1e-6:
                continue
            a,b=index[left["chord"]],index[right["chord"]]
            if a==b: continue
            point=right["start"]
            low_t=max(left["start"]+TEMPORAL["min_segment"],point-TEMPORAL["radius"])
            high_t=min(right["end"]-TEMPORAL["min_segment"],point+TEMPORAL["radius"])
            if high_t<=low_t or not low_t<=point<=high_t: continue
            lo,hi=np.searchsorted(times,[low_t,high_t])
            stop=min(len(times),hi+1)
            candidates=[point]+[float(t) for t in times[lo:stop] if low_t<=t<=high_t]
            center=int(np.searchsorted(times,point))
            def acoustic(t):
                j=int(np.searchsorted(times,t))
                return float(((cumulative[a,j]-cumulative[a,center])-(cumulative[b,j]-cumulative[b,center]))*tstep)
            baseline_onset=onset_support(point,a,b) if use_onsets else 0.
            def objective(t):
                onset=TEMPORAL["onset_bonus"]*(onset_support(t,a,b)-baseline_onset) if use_onsets else 0.
                return acoustic(t)-TEMPORAL["shift_penalty"]*abs(t-point)+onset
            best=max(candidates,key=lambda t:(objective(t),-abs(t-point)))
            if abs(best-point)<1e-7 or objective(best)<TEMPORAL["min_gain"]: continue
            # An onset alone may not override contrary harmonic evidence.
            if acoustic(best)<0: continue
            best=round(best,4)
            if not left["start"]<best<right["end"]: continue
            left["end"]=right["start"]=best
            changes["shifted_boundaries"]+=1
            changes["absolute_shift_seconds"]+=abs(best-point)
            changes["earlier_boundaries" if best<point else "later_boundaries"]+=1
        return ng.validate_segments(out,duration),dict(changes)
    plain,c1=refine(False)
    onset,c2=refine(True)
    changes=Counter(c2)
    recovery=[]
    for seg in onset:
        label=seg["chord"]
        a,z=float(seg["start"]),float(seg["end"])
        if label not in index or z-a<2*TEMPORAL["recovery_min_duration"]:
            recovery.append({**seg}); continue
        base=index[label]
        l,r=np.searchsorted(times,[a,z])
        if r-l<2:
            recovery.append({**seg}); continue
        # Detect sustained, jointly supported new chord runs without labels or reference boundaries.
        local=score[:,l:r]
        best=np.argmax(local,axis=0)
        cols=np.arange(r-l)
        valid=(best!=base)&active[l:r]&(local[best,cols]-local[base,cols]>=TEMPORAL["recovery_margin"])
        valid&=(d[best,l+cols]-d[base,l+cols]>=.04)&(p[best,l+cols]-p[base,l+cols]>=.04)
        valid&=(np.count_nonzero(pc[:,l:r]>1e-12,axis=0)>=2)
        spans=[]
        j=0
        while j<len(best):
            if not valid[j]:
                j+=1; continue
            k=j+1
            while k<len(best) and valid[k] and best[k]==best[j]:
                k+=1
            x=max(a,float(times[l+j]))
            y=min(z,float(times[l+k]) if l+k<len(times) else duration)
            if x-a<TEMPORAL["min_segment"]: x=a
            if z-y<TEMPORAL["min_segment"]: y=z
            if y-x>=TEMPORAL["recovery_min_duration"] and y-x<=(z-a)*TEMPORAL["recovery_max_fraction"]:
                target=int(best[j])
                gain=float(np.mean(local[target,j:k]-local[base,j:k]))*(y-x)
                if onset_support(x,base,target)>0:
                    spans.append((gain,x,y,target))
            j=k
        if not spans:
            recovery.append({**seg}); continue
        _,x,y,target=max(spans)
        x,y=round(x,4),round(y,4)
        if x>a: recovery.append({"start":a,"end":x,"chord":label})
        recovery.append({"start":x,"end":y,"chord":names[target]})
        if y<z: recovery.append({"start":y,"end":z,"chord":label})
        changes["recovered_candidate_regions"]+=1
        changes["candidate_region_seconds"]+=y-x
    recovered=ng.validate_segments(merge(recovery),duration)
    return dict(zip(NEW,(plain,onset,recovered))),dict(zip(NEW,(c1,c2,dict(changes))))


def annotate_extensions(ng,pred,dc,roll,times):
    import numpy as np
    presence=np.zeros((12,len(times)),dtype=bool)
    for pitch in range(128):
        presence[pitch%12]|=roll[pitch]>0
    relative=dc/np.maximum(dc.max(axis=0),1e-12)
    out=[]
    for seg in pred:
        label=ng.canonical_chord(seg["chord"]) or "N"
        if label=="N":
            out.append({**seg,"chord":label}); continue
        root,family=label.split(":")
        r=ng.M1_NOTES.index(root)
        basic=set(ng.QUALITIES[family])
        frames=(times>=seg["start"])&(times<seg["end"])
        if not frames.any():
            out.append({**seg,"chord":label}); continue
        p,d=presence[:,frames],relative[:,frames]
        base_on=p[[(r+i)%12 for i in basic]].sum(axis=0)>=2
        candidates=[]
        qualities=ng.MAJOR_FAMILY if family=="maj" else ng.MINOR_FAMILY
        for q in sorted(qualities):
            if q==family: continue
            extra=set(ng.QUALITIES[q])-basic
            if not extra: continue
            pcs=[(r+i)%12 for i in sorted(extra)]
            joint=float((p[pcs].all(axis=0)&base_on).mean())
            strength=float(d[pcs].mean(axis=1).min())
            if joint<PARAMS["extension_joint_min"] or strength<PARAMS["extension_dc_relative_min"]: continue
            rival=11 if 10 in extra else 10 if 11 in extra else None
            if rival is not None and p[(r+rival)%12].mean()>=joint-PARAMS["extension_competitor_margin"]: continue
            value=joint+.25*strength-PARAMS["extension_complexity_penalty"]*(len(extra)-1)
            candidates.append((value,len(extra),q))
        if candidates:
            maximal=[x for x in candidates if not any(set(ng.QUALITIES[x[2]])<set(ng.QUALITIES[y[2]]) for y in candidates)]
            label=root+":"+max(maximal)[2]
        out.append({**seg,"chord":label})
    return out

def oracle_counts(ng,ref,pred,duration,eligible,normalize_prediction):
    import numpy as np
    names=(*FROZEN,*NEW)
    cuts=ng.m1_boundaries(duration,ref,*(pred[n] for n in names))
    mid=[(x+y)/2 for x,y in zip(cuts,cuts[1:])]
    labels=ng.label_values(ref,mid,"U")
    guesses={n:ng.label_values(pred[n],mid,"N") for n in names}
    c=Counter()
    for i,(label,seconds) in enumerate(zip(labels,np.diff(cuts))):
        if not eligible(label): continue
        w=float(seconds)
        ok={n:normalize_prediction(g[i])==label for n,g in guesses.items()}
        c["eligible_seconds"]+=w
        c["control_correct_seconds"]+=w*ok[CONTROL]
        c["frozen_correct_seconds"]+=w*any(ok[n] for n in FROZEN)
        c["all_correct_seconds"]+=w*any(ok.values())
        for n,v in ok.items(): c["correct:"+n]+=w*v
    return dict(c)

def oracle_summary(rows):
    c=combine(r["oracle"] for r in rows)
    denominator=c.get("eligible_seconds",0.)
    return {"counts":c,"accuracy_pp":{k:100*c.get(k,0.)/denominator if denominator else None for k in
                ("control_correct_seconds","frozen_correct_seconds","all_correct_seconds")},
            "annotation_only":True}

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

def summary(rows, names, metric):
    out = {}
    for name in names:
        c = combine(r["counts"][name] for r in rows)
        out[name] = {"metrics": metric(c), "counts": c,
                     "paired_seconds": combine(r["paired"][name] for r in rows)}
    base = out[CONTROL]["metrics"]
    dc = out[DC]["metrics"]
    for name,item in out.items():
        item["delta_vs_dc_pp"]={k:item["metrics"][k]-dc[k] if item["metrics"][k] is not None and dc[k] is not None else None for k in METRICS}
        item["paired_vs_dc_seconds"]=combine(r["paired_dc"][name] for r in rows)
    for item in out.values():
        item["delta_pp"] = {k: item["metrics"][k]-base[k] if item["metrics"][k] is not None and base[k] is not None else None for k in METRICS}
    for n,item in out.items():
        c=combine(r["expanded"][n] for r in rows)
        item["expanded_counts"]=c
        item["expanded_metrics"]={}
        for key,num,den in (("exact_chord_accuracy","exact_correct_seconds","supported_seconds"),
                            ("coverage_of_root_eligible","supported_seconds","root_seconds"),
                            ("extended_exact_accuracy","correct_extended_seconds","reference_extended_seconds"),
                            ("triad_exact_accuracy","correct_triad_seconds","reference_triad_seconds")):
            item["expanded_metrics"][key]=100*c.get(num,0.)/c[den] if c.get(den,0.) else None
    exact_base=out[QC04]["expanded_metrics"]
    for item in out.values():
        item["expanded_delta_vs_qc04_pp"]={k:v-exact_base[k] if v is not None and exact_base[k] is not None else None for k,v in item["expanded_metrics"].items()}
    return {"recordings":len(rows),"results":out,"oracle":oracle_summary(rows)}

def run_dataset(args, ng, idmt, er, workers, chordino, env, dataset):
    import numpy as np
    from evaluate_guitarset import get_reference_path
    from collections import defaultdict
    names = (*FROZEN, *NEW)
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
    if not args.smoke and len(entries)!=(180 if dataset=="guitarset" else 505):
        raise ValueError("Q-D recording count changed")
    if args.smoke:
        entries=[entries[0],entries[12]] if dataset=="idmt" and len(entries)>12 else entries[:1]
    inputs = []
    for e in entries:
        sha = digest(e["audio_path"])
        if dataset=="guitarset" and sha!=e["sha256"]:
            raise ValueError(f"Audio hash mismatch: {e['id']}")
        e["sha"] = sha
        inputs.append([e["id"],sha,digest(e["ref_path"]),digest(e["jams_path"]) if dataset=="guitarset" else None])
    sig = signature([env, dataset, args.engines, args.smoke, inputs])
    folder = root/sig/("smoke" if args.smoke else "full")/"Q-D"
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
        events=workers["basicpitch"].predict(audio)["notes"]
        roll=event_roll(events,times)
        pc,pb=ng.features_from_roll(roll,True)
        dc=ng.norm_columns(align_chroma(workers["deepchroma"].predict(audio),times))
        p,unsupported=chordino_extract(chordino,audio,duration,idmt)
        diagnostics={"chordino_unprojectable_labels":unsupported}
        internal=frozen_predictions(ng,a,b,dc,pc,pb,energy,duration,ng.validate_segments(p,duration))
        pred={n:internal[n] for n in (DC,CONTROL,BOTH,STABLE)}
        qc=rerank(ng,internal,dc,pc,pb,b,times,duration)
        pred[QC04]=pred[CONTROL]
        pred[QC05]=qc[QC_NEW[2]]
        temporal,changes=temporal_predictions(ng,pred[CONTROL],dc,pc,pb,b,events,times,duration)
        pred.update(temporal)
        diagnostics.update(changes)
        full={n:full_labels(ng,p) for n,p in pred.items()}
        for n in (QC04,QC05,*NEW):
            full[n]=annotate_extensions(ng,pred[n],dc,roll,times)
            if len(full[n])!=len(pred[n]) or any(ng.project_chord(x["chord"])!=y["chord"] or x["start"]!=y["start"] or x["end"]!=y["end"] for x,y in zip(full[n],pred[n])):
                raise ValueError("Extension path changed family or timing")
        expanded={}
        if dataset=="guitarset":
            reference,expected = ng.load_guitarset_reference(e,"performed")
            counts = {n:ng.compact_eval(e,p,duration)[0] for n,p in pred.items() if n!=QC04}
            counts[QC04]=counts[CONTROL].copy()
            expanded={n:ng.expanded_counts(reference,p,duration)[0] for n,p in full.items()}
            for n,p in full.items():
                d=ng.ng_diagnostics(reference,p,duration)
                for key in ("reference_extended_seconds","correct_extended_seconds","reference_triad_seconds","correct_triad_seconds","inserted_extension_seconds","omitted_extension_seconds","confused_extension_seconds"):
                    expanded[n][key]=d.get(key,0.)
            paired = {n: ng.paired_counts(expected,pred[CONTROL],p,float(reference["duration"])) for n,p in pred.items()}
            paired_dc = {n: ng.paired_counts(expected,pred[DC],p,float(reference["duration"])) for n,p in pred.items()}
            oracle = oracle_counts(ng,expected,pred,float(reference["duration"]),lambda x:x in ng.M1_CHORDS,lambda x:x)
        else:
            reference,_,_,_ = idmt.parse(e["ref_path"],e["duration"])
            counts = {n: idmt.counts(reference,p,full[n],er.evaluate_transitions) for n,p in pred.items()}
            expanded={n:{"supported_seconds":v.get("exact",0.),"exact_correct_seconds":v.get("exact_ok",0.),
                         "root_seconds":v.get("root",0.),"reference_extended_seconds":v.get("expanded",0.),
                         "correct_extended_seconds":v.get("expanded_ok",0.),"reference_triad_seconds":v.get("triad",0.),
                         "correct_triad_seconds":v.get("triad_ok",0.)} for n,v in counts.items()}
            eligible = sum(b-a for a,b,r,q,f,_,_ in reference if f not in ("U","N"))
            if abs(counts[CONTROL].get("family",0)-eligible)>.05:
                raise ValueError(f"IDMT reference coverage mismatch: {e['id']}")
            paired = {n: idmt_pair(idmt,reference,pred[CONTROL],p) for n,p in pred.items()}
            paired_dc = {n: idmt_pair(idmt,reference,pred[DC],p) for n,p in pred.items()}
            refs = [{"start":a,"end":b,"chord":f} for a,b,r,q,f,_,_ in reference]
            oracle = oracle_counts(ng,refs,pred,float(e["duration"]),lambda x:x not in ("U","N"),lambda x:idmt.label(x)[2])
        for n in names:
            for key in ("supported_seconds","root_seconds","reference_extended_seconds","reference_triad_seconds"):
                if abs(expanded[n].get(key,0.)-expanded[CONTROL].get(key,0.))>.02:
                    raise ValueError(f"Expanded evaluation coverage mismatch: {e['id']} {n} {key}")
        denom,correct = ("harmonic","chord_correct") if dataset=="guitarset" else ("family","family_ok")
        for n in names:
            if abs(counts[n].get(denom,0)-counts[CONTROL].get(denom,0))>.01:
                raise ValueError(f"Evaluation coverage mismatch: {e['id']} {n}")
            diff = counts[n].get(correct,0)-counts[CONTROL].get(correct,0)
            pair = paired[n]
            if abs(diff-pair["recovered_seconds"]+pair["regressed_seconds"])>.02:
                raise ValueError(f"Paired count mismatch: {e['id']} {n}")
            dc_diff=counts[n].get(correct,0.)-counts[DC].get(correct,0.)
            dc_pair=paired_dc[n]
            if abs(dc_diff-dc_pair["recovered_seconds"]+dc_pair["regressed_seconds"])>.02:
                raise ValueError(f"DC paired count mismatch: {e['id']} {n}")
        for n in (*FROZEN,*NEW):
            if abs(oracle.get("correct:"+n,0.)-counts[n].get(correct,0.))>.02:
                raise ValueError(f"Oracle mismatch: {e['id']} {n}")
        if abs(oracle.get("eligible_seconds",0.)-counts[DC].get(denom,0.))>.02:
            raise ValueError(f"Oracle coverage mismatch: {e['id']}")
        row = {"signature":sig,"id":e["id"],"group":e["group"],"style":e["style_group"],
               "capture":e.get("capture",""),"piece":e.get("piece",""),"counts":counts,"paired":paired,
               "expanded":expanded,"diagnostics":diagnostics,"paired_dc":paired_dc,"oracle":oracle}
        ng.compact_save(path,row)
        rows.append(row)
        if dataset=="idmt":
            shutil.rmtree(cache)
            high.mkdir(parents=True,exist_ok=True)
        print(f"[{i}/{len(entries)}] {e['id']}",flush=True)
    groups = {}
    for key in ("group","style","capture"):
        groups[key] = {v:summary([r for r in rows if r[key]==v],names,metric) for v in sorted({r[key] for r in rows}) if v}
    overall = summary(rows,names,metric)
    reproduction = {}
    if not args.smoke:
        for k,g in groups["group"].items():
            for n in (DC,CONTROL,BOTH,STABLE,QC04,QC05):
                history=HISTORY[k][CONTROL if n==QC04 else n]
                reproduction[k+"/"+n]=all(abs(g["results"][n]["metrics"][m]-v)<.01 for m,v in zip(METRICS,history) if v is not None)
            for n,v in EXACT_HISTORY[k].items():
                reproduction[k+"/"+n+"/exact"]=abs(g["results"][n]["expanded_metrics"]["exact_chord_accuracy"]-v)<.01
    if dataset=="idmt":
        audit_brief = {"valid_pairs": audit["valid_pairs"],"issues":audit["issues"],"unknown_label_seconds":audit["unknown_label_seconds"]}
    else:
        audit_brief = {}
    report = {"version":VERSION,"signature":sig,"dataset":dataset,"smoke":args.smoke,"engines":args.engines,
              "environment":env,"audit":audit_brief,"overall":overall,"groups":groups,
              "control_reproduction":reproduction,"elapsed_seconds":round(time.perf_counter()-start,2),
              "warning":"All datasets are previously evaluated; no sealed holdout. Basic Pitch used GuitarSet. Chordino projection is frozen to reproduce Q-A (unsupported labels become N). Oracle uses annotations only for retrospective diagnostics, never as model input.",
              "recipes":{"frozen_qc":PARAMS,"temporal":TEMPORAL},
              "temporal_diagnostics":{n:combine(r["diagnostics"][n] for r in rows) for n in NEW},
              "chordino_unsupported_labels": combine(r["diagnostics"].get("chordino_unprojectable_labels",{}) for r in rows)}
    ng.compact_save(folder/"ablation.json",report)
    with (folder/"per_recording.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.writer(f)
        writer.writerow(["id","group","style","capture","piece","config",*METRICS,"recovered_seconds","regressed_seconds","dc_recovered_seconds","dc_regressed_seconds","exact_chord_accuracy"])
        for r in rows:
            for n in names:
                m=metric(r["counts"][n]); pair=r["paired"][n]
                writer.writerow([r[k] for k in ("id","group","style","capture","piece")]+[n]+[m[k] for k in METRICS]+[pair["recovered_seconds"],pair["regressed_seconds"],r["paired_dc"][n]["recovered_seconds"],r["paired_dc"][n]["regressed_seconds"],100*r["expanded"][n].get("exact_correct_seconds",0.)/r["expanded"][n]["supported_seconds"] if r["expanded"][n].get("supported_seconds",0.) else None])
    for k,g in groups["group"].items():
        print("\n"+k)
        for n,item in g["results"].items():
            print(n," | ".join(f"{m}: {ng.show(item['metrics'][m])}" for m in METRICS),
                  f"| delta vs QB-02: {ng.show(item['delta_pp']['chord_accuracy'])} pp")
        o=g["oracle"]
        print("Oracle (annotation-only):", " | ".join(f"{key}: {ng.show(value)}%" for key,value in o["accuracy_pp"].items()))
        print("Exact chord (supported vocabulary):"," | ".join(n+": "+ng.show(v["expanded_metrics"]["exact_chord_accuracy"]) for n,v in g["results"].items()))
        print("Exact delta vs QC-04:", " | ".join(n+": "+ng.show(g["results"][n]["expanded_delta_vs_qc04_pp"]["exact_chord_accuracy"])+" pp" for n in NEW))
    print("Temporal diagnostics:",json.dumps(report["temporal_diagnostics"],separators=(",",":")))
    print("Control reproduction:",reproduction)
    print("Elapsed seconds:",report["elapsed_seconds"])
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
    parser.add_argument("--sonic-annotator",default=r"C:\Tools\SonicAnnotator\sonic-annotator.exe" if os.name=="nt" else "sonic-annotator")
    parser.add_argument("--idmt-root",type=Path,default=BASE/"aria_datasets"/"idmt_guitar"/"IDMT-SMT-GUITAR_V2"/"dataset4")
    parser.add_argument("--allow-missing",action="store_true")
    parser.add_argument("--keep-checkpoints",action="store_true")
    args=parser.parse_args()
    if args.worker:
        worker(args.worker); return
    if sum([args.full,args.doctor,args.smoke])!=1:
        parser.error("Choose --full, --doctor or --smoke")
    args.engines=list(dict.fromkeys(args.engines))
    if set(args.engines)!=set(ENGINES):
        parser.error("Q-D requires all three engines to compare matched predictions")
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
        env["control"]=ng.CONFIGS["L5-12-A"]
        env["hybrid_control"]={"name":CONTROL,"bass_mix":.25}
        for k,v in FROZEN_ENV.items():
            if env[k]!=v:
                raise RuntimeError(f"Frozen Q-A environment mismatch: {k}")
        for n,v in FROZEN_ENGINES.items():
            if info[n]!=v:
                raise RuntimeError(f"Frozen Q-A engine signature mismatch: {n}")
        if args.doctor:
            print(json.dumps(env,indent=2,default=str)); print("Q-D preflight OK"); return
        if args.dataset in ("both","guitarset"):
            run_dataset(args,ng,idmt,er,workers,chordino,env,"guitarset")
        if args.dataset in ("both","idmt"):
            run_dataset(args,ng,idmt,er,workers,chordino,env,"idmt")
    finally:
        for w in workers.values():
            w.close()

if __name__=="__main__":
    main()
