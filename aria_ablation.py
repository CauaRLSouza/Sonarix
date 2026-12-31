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

VERSION = "8.3-RC"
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
QD02 = "QD-02-ONSET"
QD03 = "QD-03-RECOVERY"
QC_NEW = ("QC-01-CANDIDATES", "QC-02-TOP3", "QC-03-SELECTIVE")
QD_NEW = ("QD-01-BOUNDARY", QD02, QD03)
QE = ("QE-01-CONTEXT", "QE-02-JOINT", "QE-03-SELECTIVE")
RB_MODES = ("RB1-01-COSINE", "RB1-02-TONAL", "RB1-03-MULTISCALE", "RB1-04-PEAKS")
RB_CONFIG = {"grid_seconds": .05, "local_seconds": 4., "peak_height": .60,
             "peak_spacing": .15, "cut_strength": .035, "neutral_score": .45,
             "cosine_floor": .02, "tonal_floor": .08,
             "single_window": .20, "multi_windows": [.12,.24,.48]}
RB2_MODES = ("RB2-01-RECOVER-N", "RB2-02-REJECT-N", "RB2-03-BIDIR", "RB2-04-PERSISTENT")
RB2_CONFIG = {"min_note_fraction": 2/3, "dc_min": .60, "bp_min": .65, "candidate_slack": .035,
              "recover_below_db": 6., "reject_below_db": 3., "recover_min_seconds": .24,
              "reject_min_seconds": .20, "change_min_seconds": .36,
              "change_margin": .12, "individual_margin": .04}
RC_MODES = ("RC-01-FIXED", "RC-02-JOINT", "RC-03-ANCHORED")
RC_CONFIG = {"grid_seconds": .18, "min_span": .14, "max_span": 6.,
             "switch_cost": .08, "anchor": .10, "anchored_switch_cost": .12,
             "training_spans_per_track": 100, "ridge": .015, "folds": 3,
             "random_seed": 831, "max_iterations": 180}
BATTERIES = {"R-B.1": (RB_MODES,RB_CONFIG), "R-B.2": (RB2_MODES,RB2_CONFIG),
             "R-C": (RC_MODES,RC_CONFIG)}
CONTEXT = {"grid":.10, "max_span":6.,
    QE[0]:{"anchor":.10,"certainty":.05,"expert":.07,"switch":.075,"new_cut":0.,"relation":.012,"min_duration":0.,"selective":0.},
    QE[1]:{"anchor":.11,"certainty":.05,"expert":.065,"switch":.085,"new_cut":.045,"relation":.012,"min_duration":.18,"selective":0.},
    QE[2]:{"anchor":.15,"certainty":.09,"expert":.07,"switch":.10,"new_cut":.075,"relation":.008,"min_duration":.24,"selective":.6}}
TEMPORAL = {"radius": .30, "min_segment": .18, "min_gain": .018, "shift_penalty": .08, "onset_radius": .075, "onset_bonus": .06, "recovery_min_duration": .48, "recovery_margin": .14, "recovery_max_fraction": .55}
PARAMS = {"candidate_overlap": .20, "root_candidates": 3, "dc_weight": .65,
          "bp_weight": .35, "bass_bonus": .10, "baseline_bonus": .06,
          "expert_support_bonus": .05, "switch_margin": .04,
          "selective_dc_tolerance": .025, "selective_bp_gain": .04,
          "extension_joint_min": .35, "extension_dc_relative_min": .18,
          "extension_competitor_margin": .08, "extension_complexity_penalty": .08}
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
    return dict(zip(QD_NEW,(plain,onset,recovered))),dict(zip(QD_NEW,(c1,c2,dict(changes))))


def contextual_predictions(ng, base, experts, dc, pc, pb, bass, events, times, duration, profiles=None):
    import numpy as np
    names=tuple(ng.M1_CHORDS)
    index={n:i for i,n in enumerate(names)}
    t=np.asarray(times,dtype=float)
    if len(t)==0 or np.any(np.diff(t)<=0) or not np.isfinite(t).all():
        raise ValueError("Invalid contextual frame grid")
    templates=np.zeros((24,12))
    for i in range(24):
        templates[i,(i//2+np.array([0,3 if i%2 else 4,7]))%12]=1/np.sqrt(3)
    def unit(x):
        return x/np.maximum(np.linalg.norm(x,axis=0,keepdims=True),1e-12)
    d,p=templates@unit(dc),templates@unit(pc)
    active=np.linalg.norm(pc,axis=0)>1e-12
    low=.75*bass+.25*pb
    low=low/np.maximum(low.sum(axis=0,keepdims=True),1e-12)
    acoustic=(1-.30*active)*d+.30*active*p+.10*np.repeat(low,2,axis=0)
    # Continuous integral of frame evidence, including fractional frame boundaries.
    step=float(np.median(np.diff(t))) if len(t)>1 else max(duration,.01)
    edges=np.r_[t,max(t[-1]+step,duration)]
    widths=np.diff(edges)
    cumul=np.column_stack((np.zeros(24),np.cumsum(acoustic*widths,axis=1)))
    def integrals(cuts):
        return np.stack([np.interp(cuts,edges,v) for v in cumul]).T
    onset=np.array([float(e[0]) for e in events if e[3]>=.3 and e[1]-e[0]>=.08],dtype=float)
    onset=np.sort(onset)
    shared=templates@templates.T
    distance=1-shared
    np.fill_diagonal(distance,0.)
    # Keep N fixed and decode only contiguous harmonic blocks. No labels or rhythm from annotations.
    blocks=[]
    for s in base:
        if s["chord"] not in index:
            blocks.append((False,[s]))
        elif blocks and blocks[-1][0] and abs(blocks[-1][1][-1]["end"]-s["start"])<1e-6:
            blocks[-1][1].append(s)
        else:
            blocks.append((True,[s]))
    def merge(stream):
        out=[]
        for seg in stream:
            s=dict(seg)
            if out and out[-1]["chord"]==s["chord"] and abs(out[-1]["end"]-s["start"])<1e-6:
                out[-1]["end"]=s["end"]
            elif s["end"]>s["start"]:
                out.append(s)
        return out
    def decode(block,mode):
        start,end=block[0]["start"],block[-1]["end"]
        spec=CONTEXT[QE[1] if mode in RB_MODES else mode]
        baseline_cuts=np.array(sorted({float(s[k]) for s in block for k in ("start","end")}))
        expert_cuts=sorted({float(s[k]) for stream in experts for s in stream for k in ("start","end") if start<float(s[k])<end})
        if mode==QE[0]:
            cuts=baseline_cuts
        else:
            grid=np.arange(start+CONTEXT["grid"],end,CONTEXT["grid"])
            extra=profiles["multiscale"]["peaks"] if mode==RB_MODES[3] else ()
            cuts=np.array(sorted({round(float(x),4) for x in [*baseline_cuts,*expert_cuts,*grid,*extra] if start<x<end}|{float(start),float(end)}))
            cuts=cuts[(cuts>=start)&(cuts<=end)]
        if len(cuts)<2:
            return [dict(s) for s in block]
        delta=np.diff(cuts)
        if np.any(delta<=0):
            raise ValueError("Nonpositive contextual intervals")
        midpoint=(cuts[:-1]+cuts[1:])/2
        a=np.diff(integrals(cuts),axis=0)/delta[:,None]
        if not np.any(np.abs(a)>1e-12):
            return [dict(s) for s in block]
        bidx=np.array([index[x] for x in ng.label_values(block,midpoint,"N")])
        anchor=np.eye(24)[bidx]
        support=np.zeros_like(a)
        # Votes are acoustic observations rather than reference labels or a fixed chord progression.
        for stream in experts:
            labels=ng.label_values(stream,midpoint,"N")
            for i,label in enumerate(labels):
                if label in index: support[i,index[label]]+=1/len(experts)
        rows=np.arange(len(midpoint))
        baseline_a=a[rows,bidx]
        # A well-supported, locally unambiguous baseline is expensive to replace.
        rival=a.copy()
        rival[rows,bidx]=-np.inf
        certainty=np.clip((baseline_a-rival.max(axis=1))/.20,0,1)
        evidence=a+spec["expert"]*support+anchor*(spec["anchor"]+spec["certainty"]*certainty[:,None])
        if spec["selective"]:
            # Context is not allowed to overpower a strongly contradictory acoustic observation.
            evidence-=spec["selective"]*np.maximum(0,baseline_a[:,None]-a-.025)
        prefix=np.vstack((np.zeros(24),np.cumsum(evidence*delta[:,None],axis=0)))
        def transition_at(ti):
            near_baseline=float(np.min(np.abs(baseline_cuts-ti)))<=.045
            near_expert=any(abs(x-ti)<=.045 for x in expert_cuts)
            lo=max(start,ti-.14); hi=min(end,ti+.14)
            if ti>lo and hi>ti:
                u=integrals([lo,ti,hi])
                prev=(u[1]-u[0])/(ti-lo)
                nxt=(u[2]-u[1])/(hi-ti)
                # A change in relative chord evidence, rather than an onset alone.
                novelty=min(1.,float(np.max(np.abs((nxt-nxt.mean())-(prev-prev.mean()))))/.30)
            else:
                novelty=0.
            j=np.searchsorted(onset,ti)
            nearby=any(abs(float(onset[k])-ti)<=.075 for k in (j-1,j) if 0<=k<len(onset))
            support_cut=max(.85 if near_baseline else 0.,.45 if near_expert else 0.,novelty)
            if nearby: support_cut=min(1.,support_cut+.15*novelty)
            cost=spec["switch"]*(1-.55*support_cut)
            if not near_baseline: cost+=spec["new_cut"]*(1-.70*support_cut)
            if mode in RB_MODES:
                profile=profiles[("cosine","tonal","multiscale","multiscale")[RB_MODES.index(mode)]]
                salience=float(np.interp(ti,profile["times"],profile["score"]))
                cost=max(0.,cost+RB_CONFIG["cut_strength"]*(RB_CONFIG["neutral_score"]-salience))
            penalty=cost+spec["relation"]*distance
            np.fill_diagonal(penalty,0.)
            return penalty
        n=len(cuts)
        # Segmental dynamic programming. The fixed-grid version uses one original interval
        # at a time; joint versions can choose start/end freely on the candidate lattice.
        incoming=np.full((n,24),-np.inf)
        incoming[0]=0
        prevstate=np.full((n,24),-1,dtype=int)
        backstart=np.full((n,24),-1,dtype=int)
        values=np.full((n,24),-np.inf)
        state_ids=np.arange(24)
        for j in range(1,n):
            if mode==QE[0]:
                starts=np.array([j-1],dtype=int)
            else:
                lo=int(np.searchsorted(cuts,cuts[j]-CONTEXT["max_span"],side="left"))
                hi=int(np.searchsorted(cuts,cuts[j]-spec["min_duration"]+1e-8,side="right"))
                starts=np.arange(lo,min(j,hi),dtype=int)
                if not len(starts): continue
            proposals=incoming[starts]+prefix[j]-prefix[starts]
            best=np.argmax(proposals,axis=0)
            values[j]=proposals[best,state_ids]
            backstart[j]=starts[best]
            if j<n-1:
                trans=values[j,:,None]-transition_at(float(cuts[j]))
                prevstate[j]=trans.argmax(axis=0)
                incoming[j]=trans[prevstate[j],state_ids]
        if not np.isfinite(values[-1]).any():
            return [dict(s) for s in block]
        state=int(values[-1].argmax())
        j=n-1
        output=[]
        while j>0:
            i=int(backstart[j,state])
            if i<0 or i>=j: raise ValueError("Invalid contextual traceback")
            output.append({"start":float(cuts[i]),"end":float(cuts[j]),"chord":names[state]})
            if i==0: break
            state=int(prevstate[i,state])
            if state<0: raise ValueError("Missing contextual predecessor")
            j=i
        return merge(reversed(output))
    result={}
    diagnostics={}
    base_cuts={round(float(s["start"]),4) for s in base[1:]}
    for mode in (QE[1], *RB_MODES) if profiles is not None else (QE[1],):
        raw=[]
        for harmonic,block in blocks:
            raw.extend(decode(block,mode) if harmonic else [dict(s) for s in block])
        pred=ng.validate_segments(merge(raw),duration)
        cuts={round(float(s["start"]),4) for s in pred[1:]}
        # Check all silence and coverage boundaries before any reference evaluation.
        allcuts=ng.m1_boundaries(duration,base,pred)
        mid=[(a+b)/2 for a,b in zip(allcuts,allcuts[1:])]
        x=ng.label_values(base,mid,"N"); y=ng.label_values(pred,mid,"N")
        if any((a=="N")!=(b=="N") for a,b in zip(x,y)):
            raise ValueError("Context decoder changed frozen silence")
        changed=sum(z-a for a,z,l,r in zip(allcuts,allcuts[1:],x,y) if l!=r)
        result[mode]=pred
        diagnostics[mode]={"added_boundaries":len(cuts-base_cuts),"removed_boundaries":len(base_cuts-cuts),
                           "changed_seconds":changed,"baseline_boundaries":len(base_cuts),"predicted_boundaries":len(cuts)}
    return result,diagnostics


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


def write_json(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(",",":")),encoding="utf-8")
    tmp.replace(path)


def external_metrics(c):
    def ratio(a,b): return 100*a/b if b else None
    get=lambda k:c.get(k,0)
    return {"chord_accuracy":ratio(get("chord_correct"),get("harmonic")),
            "root_accuracy":ratio(get("root_correct"),get("harmonic")),
            "extended_root_accuracy":ratio(get("extended_correct"),get("extended_duration")),
            "transition_f1":ratio(2*get("transition_matched"),get("transition_expected")+get("transition_predicted")),
            "temporal_f1":ratio(2*get("temporal_matched"),get("temporal_expected")+get("temporal_predicted")),
            "exact_chord_accuracy":ratio(get("exact_correct"),get("exact_duration"))}


RWC_ROOT=BASE/"aria_datasets"/"rwc"
RWC_PITCHES=("C","C#","D","D#","E","F","F#","G","G#","A","A#","B")
RWC_QUALITIES={"maj","min","7","maj7","min7","dim","dim7","hdim7","aug","sus2","sus4","maj6","min6","9","maj9","min9","add9"}
RWC_MAJOR={"maj","7","maj7","maj6","9","maj9","add9"}
RWC_MINOR={"min","min7","min6","min9"}
RWC_ALIASES={"":"maj","m":"min","m7":"min7","6":"maj6","sus":"sus4","min7(b5)":"hdim7","maj(9)":"add9"}
RWC_EPS=1e-6
RWC_END_TOL=.05

def rwc_label(raw):
    import re
    label=raw.strip().replace("♭","b").replace("♯","#")
    if label in ("N","X","U"):
        return {"kind":"no_chord" if label=="N" else "unknown","root":None,"quality":None,"canonical":None,"family":None,"inversion":False}
    m=re.fullmatch(r"([A-G])([#b]*)(?::([^/]*))?(?:/([^/]+))?",label)
    if not m:
        return {"kind":"unparsed","root":None,"quality":None,"canonical":None,"family":None,"inversion":"/" in label}
    letter,acc,quality,bass=m.groups()
    if len(acc)>2:
        return {"kind":"unparsed","root":None,"quality":None,"canonical":None,"family":None,"inversion":bool(bass)}
    root=RWC_PITCHES[({"C":0,"D":2,"E":4,"F":5,"G":7,"A":9,"B":11}[letter]+acc.count("#")-acc.count("b"))%12]
    q=RWC_ALIASES.get(quality or "",quality or "")
    if bass and not re.fullmatch(r"(?:[A-G][#b]{0,2}|[#b]{0,2}(?:[1-9]|1[0-3]))",bass):
        return {"kind":"unparsed_bass","root":root,"quality":q,"canonical":None,"family":None,"inversion":True}
    canonical=root+":"+q if q in RWC_QUALITIES else None
    family=root if q in RWC_MAJOR else root+"m" if q in RWC_MINOR else None
    return {"kind":"supported" if canonical else "unsupported_quality","root":root,"quality":q,"canonical":canonical,"family":family,"inversion":bool(bass)}

def audit_rwc_track(audio,ref,root):
    import math
    import wave
    try:
        with wave.open(str(audio),"rb") as w:
            sample_rate,channels,frames=w.getframerate(),w.getnchannels(),w.getnframes()
    except (wave.Error,EOFError):
        try:
            import soundfile as sf
        except ImportError as e:
            raise ValueError("Unsupported WAV header; soundfile is required for this format") from e
        info=sf.info(str(audio))
        sample_rate,channels,frames=info.samplerate,info.channels,info.frames
    duration=frames/sample_rate
    if not math.isfinite(duration) or duration<=0:
        raise ValueError("Invalid audio duration")
    counts=Counter()
    quality=Counter()
    unknown=Counter()
    unsupported=Counter()
    issues=[]
    boundaries=[]
    last_raw_end=0.
    last_clipped_end=0.
    previous_start=-1.
    rows=0
    with ref.open(encoding="utf-8-sig",newline="") as f:
        reader=csv.DictReader(f,delimiter=";")
        if reader.fieldnames!=["t_start","t_end","chord"]:
            raise ValueError(f"Unexpected CSV header: {reader.fieldnames!r}")
        for row in reader:
            line=reader.line_num
            if None in row or any(row.get(k) is None for k in ("t_start","t_end","chord")):
                issues.append({"row":line,"type":"malformed_row"})
                continue
            try:
                start,end=float(row["t_start"]),float(row["t_end"])
            except (ValueError,TypeError):
                issues.append({"row":line,"type":"invalid_timestamp"})
                continue
            if not math.isfinite(start) or not math.isfinite(end) or end<=start:
                issues.append({"row":line,"type":"invalid_interval"})
                continue
            rows+=1
            if start<previous_start-RWC_EPS:
                issues.append({"row":line,"type":"unsorted_intervals"})
            if start<last_raw_end-RWC_EPS:
                issues.append({"row":line,"type":"overlap","seconds":last_raw_end-start})
                counts["overlap_seconds"]+=last_raw_end-start
            if start< -RWC_END_TOL or end>duration+RWC_END_TOL:
                issues.append({"row":line,"type":"outside_audio","start":start,"end":end})
            previous_start=start
            last_raw_end=max(last_raw_end,end)
            a=max(0.,min(duration,start))
            z=max(0.,min(duration,end))
            if z<=a: continue
            if a>last_clipped_end+RWC_EPS:
                counts["gap_seconds"]+=a-last_clipped_end
                counts["gap_count"]+=1
                boundaries.append(a-last_clipped_end)
            # Avoid double-counting overlapping annotated seconds. Such tracks
            # are still invalid and cannot be used automatically.
            w=max(0.,z-max(a,last_clipped_end))
            last_clipped_end=max(last_clipped_end,z)
            if w<=0: continue
            label=rwc_label(row["chord"])
            counts["annotated_seconds"]+=w
            counts[label["kind"]+"_seconds"]+=w
            if label["root"] is not None:
                counts["root_seconds"]+=w
                if label["quality"] is not None: quality[label["quality"]]+=w
            if label["canonical"] is not None: counts["exact_seconds"]+=w
            if label["family"] is not None: counts["family_seconds"]+=w
            if label["inversion"]: counts["inversion_seconds"]+=w
            if label["kind"] in ("unknown","unparsed","unparsed_bass"):
                unknown[row["chord"].strip()]+=w
            if label["kind"]=="unsupported_quality":
                unsupported[label["quality"]]+=w
    if duration>last_clipped_end+RWC_EPS:
        counts["gap_seconds"]+=duration-last_clipped_end
        counts["gap_count"]+=1
        boundaries.append(duration-last_clipped_end)
    if rows==0: issues.append({"type":"empty_reference"})
    if counts["root_seconds"]<=0: issues.append({"type":"no_harmonic_reference"})
    counts["audio_seconds"]=duration
    counts["annotation_end_minus_audio_seconds"]=last_raw_end-duration
    counts["max_gap_seconds"]=max(boundaries,default=0.)
    counts["coverage_percent"]=100*counts["annotated_seconds"]/duration
    return {"id":audio.stem,"audio":audio.relative_to(root).as_posix(),"reference":ref.relative_to(root).as_posix(),
            "audio_bytes":audio.stat().st_size,"reference_sha256":digest(ref),"sample_rate":sample_rate,
            "channels":channels,"frames":frames,"rows":rows,"counts":dict(counts),
            "quality_seconds":dict(quality),"unknown_label_seconds":dict(unknown),
            "unsupported_quality_seconds":dict(unsupported),"issues":issues}



RWC_ALIGNMENT_VERSION = "1.1-QG2-alignment"
RWC_MAX_OVERHANG = 2.30


def rwc_entries(root):
    import math
    root=Path(root).resolve()
    audit_path=root/"ablation"/"audit.json"
    audit=json.loads(audit_path.read_text(encoding="utf-8-sig"))
    if audit["version"]!="1.0-QG2-audit" or audit["audio_files"]!=100 or audit["annotation_files"]!=100 or audit["readable_pairs"]!=100:
        raise ValueError("Run --audit-rwc first; expected all 100 RWC-P pairs.")
    tracks=audit["tracks"]
    if {t["id"] for t in tracks}!={f"RWC_P{i:03d}" for i in range(1,101)} or len(tracks)!=100:
        raise ValueError("Unexpected RWC track set.")
    expected_issues=Counter((t["id"],x["type"],x.get("row")) for t in tracks for x in t["issues"])
    if expected_issues!=Counter((x.get("id"),x["type"],x.get("row")) for x in audit["issues"]):
        raise ValueError("Audit contains additional dataset-level issues.")
    entries=[]
    for t in sorted(tracks,key=lambda x:x["id"]):
        rid=t["id"]
        audio,ref=(root/t["audio"]).resolve(),(root/t["reference"]).resolve()
        if (not audio.is_relative_to(root/"audio") or not ref.is_relative_to(root/"annotations") or
                audio.stem!=rid or ref.stem!=rid or audio.stat().st_size!=t["audio_bytes"] or digest(ref)!=t["reference_sha256"]):
            raise ValueError("Input changed since audit: "+rid)
        # Recheck metadata and issue types against the original audited bytes.
        current=audit_rwc_track(audio,ref,root)
        duration=current["counts"]["audio_seconds"]
        if current["frames"]!=t["frames"] or current["sample_rate"]!=t["sample_rate"] or current["channels"]!=t["channels"] or current["issues"]!=t["issues"]:
            raise ValueError("Audit metadata changed: "+rid)
        for issue in current["issues"]:
            if issue["type"]!="outside_audio" or issue["row"]!=current["rows"]+1 or not 0<=issue["start"]<duration<issue["end"]<=duration+RWC_MAX_OVERHANG:
                raise ValueError("Unreviewed structural problem: "+rid+" "+str(issue))
        with ref.open(encoding="utf-8-sig",newline="") as f:
            rows=list(csv.DictReader(f,delimiter=";"))
        if len(rows)!=current["rows"] or not rows: raise ValueError("Invalid rows: "+rid)
        segments=[]
        prev=0.
        for i,row in enumerate(rows):
            a,z=float(row["t_start"]),float(row["t_end"])
            if not math.isfinite(a) or not math.isfinite(z) or abs(a-prev)>RWC_EPS or z<=a or a<0 or a>=duration:
                raise ValueError("Unreviewed gap, overlap or interval: "+rid)
            if i<len(rows)-1 and z>duration: raise ValueError("Non-final overhang: "+rid)
            if z>duration+RWC_MAX_OVERHANG: raise ValueError("Overhang above reviewed limit: "+rid)
            label=rwc_label(row["chord"])
            if label["kind"] not in ("no_chord","supported","unsupported_quality"):
                raise ValueError("Unreviewed label: "+rid)
            segments.append({"start":prev,"end":min(duration,z),"chord":row["chord"].strip(),**label})
            prev=z
        if prev<duration-RWC_EPS: raise ValueError("Annotation ends early: "+rid)
        segments[-1]["end"]=duration
        entries.append({"id":rid,"audio":audio,"reference":ref,"ref_sha256":t["reference_sha256"],"duration":duration,
                        "segments":segments,"audio_bytes":t["audio_bytes"],"last_label_kind":segments[-1]["kind"],
                        "clipped_seconds":max(0.,prev-duration)})
    return entries



def rwc_counts(ng,er,ref,pred,full,duration):
    c=Counter()
    projected=[]
    for s in ref:
        label=s["family"] if s["family"] else "N" if s["kind"]=="no_chord" else "U"
        if projected and projected[-1]["chord"]==label: projected[-1]["end"]=s["end"]
        else: projected.append({"start":s["start"],"end":s["end"],"chord":label})
    cuts=ng.m1_boundaries(duration,ref,pred,full)
    mid=[(a+b)/2 for a,b in zip(cuts,cuts[1:])]
    labels=ng.stream_at(ref,mid)
    p=ng.label_values(pred,mid,"N")
    f=ng.label_values(full,mid,"N")
    for a,z,r,g,h in zip(cuts,cuts[1:],labels,p,f):
        w=z-a
        if r is None: raise ValueError("Missing reference in audited interval")
        if r["kind"]=="no_chord":
            c["no_chord_seconds"]+=w; c["no_chord_correct"]+=w*(g=="N")
            continue
        c["extended_duration"]+=w
        correct=h.split(":")[0]==r["root"]
        c["extended_correct"]+=w*correct
        exact=r["canonical"] is not None and h==r["canonical"]
        if r["canonical"] is not None:
            c["exact_duration"]+=w; c["exact_correct"]+=w*exact
        if r["family"] is not None:
            c["harmonic"]+=w; c["chord_correct"]+=w*(g==r["family"]); c["root_correct"]+=w*correct
    ev=er.evaluate_transitions(projected,pred)
    for prefix,source in (("transition",ev),("temporal",ev["temporal"])):
        for key in ("expected","predicted","matched"): c[prefix+"_"+key]=source[key]
    return dict(c)

def rwc_metrics(c):
    out=external_metrics(c)
    for metric,denom,numer in (("exact_all_root_eligible","extended_duration","exact_correct"),("no_chord_accuracy","no_chord_seconds","no_chord_correct")):
        out[metric]=100*c.get(numer,0)/c[denom] if c.get(denom,0) else None
    return out


PRIMARY = QE[1]
HISTORY = {'guitarset': {'development_00_03': {'metrics': {'chord_accuracy': 87.84604049267284,
                                                 'root_accuracy': 90.11822725108891,
                                                 'extended_root_accuracy': 86.71101573259102,
                                                 'transition_f1': 70.51070840197694,
                                                 'temporal_f1': 78.85777045579351,
                                                 'exact_chord_accuracy': 74.35028356708737},
                                     'events': {'expected': 854,
                                                'detected': 967,
                                                'matched_harmonic': 642,
                                                'matched_temporal': 718}},
               'former_holdout_04_05': {'metrics': {'chord_accuracy': 80.9944148769506,
                                                    'root_accuracy': 83.45629393322388,
                                                    'extended_root_accuracy': 76.22376458982455,
                                                    'transition_f1': 56.97560975609756,
                                                    'temporal_f1': 71.8048780487805,
                                                    'exact_chord_accuracy': 62.21344657951317},
                                        'events': {'expected': 452,
                                                   'detected': 573,
                                                   'matched_harmonic': 292,
                                                   'matched_temporal': 368}},
               'all': {'metrics': {'chord_accuracy': 85.47832620905633,
                                   'root_accuracy': 87.81606488001387,
                                   'extended_root_accuracy': 83.21526535166888,
                                   'transition_f1': 65.63598032326071,
                                   'temporal_f1': 76.31763879128602,
                                   'exact_chord_accuracy': 70.51016236661461},
                       'events': {'expected': 1306,
                                  'detected': 1540,
                                  'matched_harmonic': 934,
                                  'matched_temporal': 1086}}},
 'idmt': {'external_IDMT_previously_evaluated': {'metrics': {'chord_accuracy': 82.73369747933863,
                                                             'root_accuracy': 85.28752652241666,
                                                             'extended_root_accuracy': 84.34836953109368,
                                                             'transition_f1': 44.747492521555515,
                                                             'temporal_f1': 64.73693471757875,
                                                             'exact_chord_accuracy': 67.53974178912196},
                                                 'events': {'expected': 6226,
                                                            'detected': 5140,
                                                            'matched_harmonic': 2543,
                                                            'matched_temporal': 3679}},
          'all': {'metrics': {'chord_accuracy': 82.73369747933863,
                              'root_accuracy': 85.28752652241666,
                              'extended_root_accuracy': 84.34836953109368,
                              'transition_f1': 44.747492521555515,
                              'temporal_f1': 64.73693471757875,
                              'exact_chord_accuracy': 67.53974178912196},
                  'events': {'expected': 6226, 'detected': 5140, 'matched_harmonic': 2543, 'matched_temporal': 3679}}},
 'rwc': {'all': {'metrics': {'chord_accuracy': 82.0465131582797,
                             'root_accuracy': 84.38960744973717,
                             'extended_root_accuracy': 83.02079653090536,
                             'transition_f1': 61.78381041974645,
                             'temporal_f1': 80.1863548806164,
                             'exact_chord_accuracy': 55.849567748000894},
                 'events': {'expected': 11036, 'detected': 11287, 'matched_harmonic': 6896, 'matched_temporal': 8950}}}}


def pct(n, d):
    return 100*n/d if d else None


def sum_counts(items):
    total = Counter()
    for item in items:
        total.update(item)
    return dict(total)


def engine_evidence(workers, chordino, idmt, audio, duration, sha, env, cache):
    import numpy as np
    key = signature(["RA-engine-v1", sha, duration, env["engines"], env["evaluate_idmt.py"]])
    path = cache/(key+".npz") if cache is not None else None
    if path is not None and path.is_file():
        with np.load(path, allow_pickle=False) as f:
            if str(f["key"]) != key:
                raise ValueError("Engine cache key mismatch")
            events = f["events"].tolist()
            dc = {"chroma": f["dc"], "fps": float(f["fps"])}
            ch = [{"start":float(a), "end":float(z), "chord":str(k)}
                  for (a,z),k in zip(f["bounds"], f["labels"])]
        return events, dc, ch, True
    events = workers["basicpitch"].predict(audio)["notes"]
    dc = workers["deepchroma"].predict(audio)
    ch, _ = chordino_extract(chordino,audio,duration,idmt)
    if path is not None:
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp,key=key,events=np.asarray(events,dtype=float).reshape(-1,4),
                            dc=np.asarray(dc["chroma"],dtype=float),fps=dc["fps"],
                            bounds=np.array([[s["start"],s["end"]] for s in ch],dtype=float),
                            labels=np.array([s["chord"] for s in ch],dtype=str))
        tmp.replace(path)
    return events, dc, ch, False


def harmonic_profiles(dc,times,duration):
    import numpy as np
    from scipy.ndimage import median_filter, percentile_filter
    from scipy.signal import find_peaks
    t=np.asarray(times,dtype=float)
    x=np.asarray(dc,dtype=float)
    cfg=RB_CONFIG
    step=cfg["grid_seconds"]
    if x.shape!=(12,len(t)) or not len(t) or not np.isfinite(x).all() or not np.isfinite(t).all() or np.any(np.diff(t)<=0):
        raise ValueError("Invalid harmonic novelty frames")
    x=np.maximum(x,0)
    grid=np.arange(0,max(duration,step),step)
    edges=np.r_[t,max(duration,t[-1]+(np.median(np.diff(t)) if len(t)>1 else step))]
    integ=np.column_stack([np.zeros(12),np.cumsum(x*np.diff(edges),axis=1)])
    def cumulative(q):
        return np.stack([np.interp(q,edges,v) for v in integ])
    k=np.arange(12)
    tonal=np.array([np.sin(7*np.pi*k/6),np.cos(7*np.pi*k/6),
                    np.sin(3*np.pi*k/2),np.cos(3*np.pi*k/2),
                    .5*np.sin(2*np.pi*k/3),.5*np.cos(2*np.pi*k/3)])
    n=max(3,int(round(cfg["local_seconds"]/step))|1)
    def normalize(raw,valid,floor):
        med=median_filter(raw,size=n,mode="nearest")
        q90=percentile_filter(raw,90,size=n,mode="nearest")
        score=np.clip((raw-med)/np.maximum(q90-med,floor),0,1)
        return np.where(valid,score,0.)
    def novelty(w):
        middle=cumulative(grid)
        left=middle-cumulative(np.maximum(0,grid-w))
        right=cumulative(np.minimum(duration,grid+w))-middle
        l,r=left.sum(axis=0),right.sum(axis=0)
        valid=(grid>=w-1e-9)&(grid+w<=duration+1e-9)&(l>1e-8)&(r>1e-8)
        left/=np.maximum(l,1e-12); right/=np.maximum(r,1e-12)
        norm=np.linalg.norm(left,axis=0)*np.linalg.norm(right,axis=0)
        cosine=np.clip(1-(left*right).sum(axis=0)/np.maximum(norm,1e-12),0,1)
        distance=np.linalg.norm(tonal@(right-left),axis=0)
        co,td=np.where(valid,cosine,0.),np.where(valid,distance,0.)
        return normalize(co,valid,cfg["cosine_floor"]),normalize(td,valid,cfg["tonal_floor"])
    cosine,tonal_score=novelty(cfg["single_window"])
    scales=np.stack([novelty(w)[1] for w in cfg["multi_windows"]])
    multi=.5*scales.max(axis=0)+.5*np.median(scales,axis=0)
    def profile(score):
        peaks,_=find_peaks(score,height=cfg["peak_height"],distance=max(1,int(np.ceil(cfg["peak_spacing"]/step-1e-9))))
        return {"times":grid,"score":score,"peaks":grid[peaks]}
    return {"cosine":profile(cosine),"tonal":profile(tonal_score),"multiscale":profile(multi)}


def complementary_predictions(ng,base,individual,dc,pc,energy,times,duration,silence_db):
    import numpy as np
    cfg=RB2_CONFIG
    names=tuple(ng.M1_CHORDS)
    index={n:i for i,n in enumerate(names)}
    n=len(names)
    t=np.asarray(times,dtype=float)
    e=np.asarray(energy,dtype=float).reshape(-1)
    dc,pc=np.asarray(dc,dtype=float),np.asarray(pc,dtype=float)
    if not len(t) or not len(e) or not np.isfinite(e).all() or not np.isfinite(t).all() or np.any(np.diff(t)<=0) or not np.isfinite(silence_db):
        raise ValueError("Invalid complementary evidence time or energy")
    if dc.shape!=(12,len(t)) or pc.shape!=dc.shape or not np.isfinite(dc).all() or not np.isfinite(pc).all():
        raise ValueError("Invalid complementary chroma")
    templates=np.zeros((n,12))
    for i in range(n):
        templates[i,(i//2+np.array([0,3 if i%2 else 4,7]))%12]=1.
    def unit(x):
        return x/np.maximum(np.linalg.norm(x,axis=0,keepdims=True),1e-12)
    d,p=templates@unit(dc)/np.sqrt(3),templates@unit(pc)/np.sqrt(3)
    score=.65*d+.35*p
    presence=pc>1e-12
    poly=presence.sum(axis=0)
    # QE boundaries plus the original acoustic frame grid (not reference timings).
    cuts=np.asarray(sorted(set(ng.m1_boundaries(duration,base))|{float(x) for x in t if 0<x<duration}))
    mid=(cuts[:-1]+cuts[1:])/2
    f=np.clip(np.searchsorted(t,mid,side="right")-1,0,len(t)-1)
    energy_cells=e[np.minimum(f,len(e)-1)]
    labels=ng.label_values(base,mid,"N")
    if any(x not in index and x!="N" for x in labels): raise ValueError("Unexpected baseline chord label")
    old=np.array([index.get(x,n) for x in labels],dtype=int)
    votes=np.zeros((n,len(mid)),dtype=np.int8)
    eng={}
    for key in (DC,BP[0],CH):
        eng[key]=ng.label_values(individual[key],mid,"N")
        ids=np.array([index.get(x,-1) for x in eng[key]],dtype=int)
        valid=np.flatnonzero(ids>=0)
        votes[ids[valid],valid]+=1
    best=np.argmax(votes,axis=0)
    j=np.arange(len(mid))
    enough=(votes[best,j]>=2)
    coverage=(templates@presence.astype(float))[best,f]
    enough&=(poly[f]>=2)&(coverage>=2)&(coverage/np.maximum(poly[f],1)>=cfg["min_note_fraction"])
    enough&=(d[best,f]>=cfg["dc_min"])&(p[best,f]>=cfg["bp_min"])
    enough&=(score[best,f]>=score[:,f].max(axis=0)-cfg["candidate_slack"])
    recovery=np.where((old==n)&enough&(energy_cells>=silence_db-cfg["recover_below_db"]),best,-1)
    quiet=(energy_cells<=silence_db-cfg["reject_below_db"])&(poly[f]==0)&(np.asarray(eng[CH])=="N")
    reject=np.where((old<n)&quiet,n,-1)
    old_safe=np.minimum(old,n-1)
    stronger=(score[best,f]-score[old_safe,f]>=cfg["change_margin"])&(d[best,f]-d[old_safe,f]>=cfg["individual_margin"])&(p[best,f]-p[old_safe,f]>=cfg["individual_margin"])
    change=np.where((old<n)&(old!=best)&enough&stronger&(energy_cells>=silence_db),best,-1)
    def sustained(proposals,min_seconds):
        result=proposals.copy()
        i=0
        while i<len(result):
            if proposals[i]<0:
                i+=1; continue
            k=i+1
            # Each intervention belongs to one unchanged baseline label.
            while k<len(result) and proposals[k]==proposals[i] and old[k]==old[i]:
                k+=1
            if cuts[k]-cuts[i]+1e-9<min_seconds: result[i:k]=-1
            i=k
        return result
    recovery=sustained(recovery,cfg["recover_min_seconds"])
    reject=sustained(reject,cfg["reject_min_seconds"])
    change=sustained(change,cfg["change_min_seconds"])
    joint=np.where(recovery>=0,recovery,reject)
    outputs={}
    for mode,proposal in zip(RB2_MODES,(recovery,reject,joint,change)):
        chosen=np.where(proposal>=0,proposal,old)
        out=[]
        for a,z,k in zip(cuts[:-1],cuts[1:],chosen):
            label=names[k] if k<n else "N"
            if out and out[-1]["chord"]==label: out[-1]["end"]=float(z)
            else: out.append({"start":float(a),"end":float(z),"chord":label})
        pred=ng.validate_segments(out,duration)
        # Explicit intervention guards (coverage and preservation of unrelated labels).
        actual=ng.label_values(pred,mid,"N")
        expected=[names[k] if k<n else "N" for k in chosen]
        if actual!=expected or any(x!=y and x!="N" and y!="N" for x,y in zip(labels,actual) if mode!=RB2_MODES[3]):
            raise ValueError("Complementary edit changed unrelated chord labels")
        if mode==RB2_MODES[3] and any((x=="N")!=(y=="N") for x,y in zip(labels,actual)):
            raise ValueError("Persistent-change variant modified N mask")
        outputs[mode]=pred
    return outputs


def no_chord_diagnostic(ng,ref,pred,base,duration):
    cuts=ng.m1_boundaries(duration,ref,pred,base)
    mid=[(a+z)/2 for a,z in zip(cuts,cuts[1:])]
    names=set(ng.M1_CHORDS)
    out={k:0. for k in ("reference_N_seconds","reference_chord_seconds","correct_N_seconds",
        "false_N_seconds","false_chord_seconds","N_to_chord_seconds","chord_to_N_seconds",
        "N_recovered_to_correct_chord_seconds","N_recovered_to_wrong_chord_seconds",
        "N_recovered_false_chord_seconds","new_correct_N_seconds","new_false_N_seconds")}
    r=ng.label_values(ref,mid,"U"); p=ng.label_values(pred,mid,"N")
    b=ng.label_values(base,mid,"N")
    for a,z,x,y,v in zip(cuts,cuts[1:],r,p,b):
        w=z-a
        # Use only N and major/minor labels eligible in the frozen projected reference;
        # U/unsupported/unannotated regions are not assumed to be silence.
        if x=="N":
            out["reference_N_seconds"]+=w
            out["correct_N_seconds"]+=w*(y=="N")
            out["false_chord_seconds"]+=w*(y!="N")
        elif x in names:
            out["reference_chord_seconds"]+=w
            out["false_N_seconds"]+=w*(y=="N")
        else:
            continue
        if v=="N" and y!="N":
            out["N_to_chord_seconds"]+=w
            k="N_recovered_false_chord_seconds" if x=="N" else "N_recovered_to_correct_chord_seconds" if x==y else "N_recovered_to_wrong_chord_seconds"
            out[k]+=w
        if v!="N" and y=="N":
            out["chord_to_N_seconds"]+=w
            out["new_correct_N_seconds" if x=="N" else "new_false_N_seconds"]+=w
    return out


def no_chord_metrics(counts):
    n=counts["reference_N_seconds"]; c=counts["reference_chord_seconds"]
    tp=counts["correct_N_seconds"]; fn=counts["false_chord_seconds"]; fp=counts["false_N_seconds"]
    return {"N_recall":pct(tp,n),"N_precision":pct(tp,tp+fp),
            "N_f1":pct(2*tp,2*tp+fp+fn),"false_N_rate":pct(fp,c),
            "false_chord_rate":pct(fn,n)}


def frozen_rb_audio(ng,idmt,workers,chordino,e,env,cache,engine_cache,compact_cache,keep_compact,battery="R-B.1"):
    import numpy as np
    a=ng.analyzer_instance()
    audio,sha=e["audio_path"],e["sha"]
    # Only features actually required by the frozen decoder. No reference labels.
    key=signature(["R-compact-v1",sha,{k:env[k] for k in ("aria.py","aria_ablation_core.py","core_versions")}])
    path=compact_cache/(key+".npz") if compact_cache is not None else None
    if path is not None and path.is_file():
        with np.load(path,allow_pickle=False) as f:
            if str(f["key"])!=key: raise ValueError("Compact feature key mismatch")
            c,b,energy,duration=f["c"],f["b"],f["energy"],float(f["duration"])
    else:
        high=cache/"high-l3-v1"
        high.mkdir(parents=True,exist_ok=True)
        raw=ng.raw_features(ng.ARIA(ng.BASE),audio,cache/(sha+".npz"))
        duration=float(raw[2])
        c,b,energy,_=ng.l3_features(a,raw,{},audio,high,sha)[:4]
        if path is not None and keep_compact:
            path.parent.mkdir(parents=True,exist_ok=True)
            tmp=path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp,key=key,c=c,b=b,energy=energy,duration=duration)
            tmp.replace(path)
    if abs(duration-float(e["duration"]))>.05:
        raise ValueError("Audio duration mismatch: "+e["id"])
    times=np.arange(c.shape[1])*a.hop_length/a.sample_rate
    events,dc_raw,ch,hit=engine_evidence(workers,chordino,idmt,audio,duration,sha,env,engine_cache)
    roll=event_roll(events,times)
    pc,pb=ng.features_from_roll(roll,True)
    dc=ng.norm_columns(align_chroma(dc_raw,times))
    internal=frozen_predictions(ng,a,b,dc,pc,pb,energy,duration,ng.validate_segments(ch,duration))
    qc=rerank(ng,internal,dc,pc,pb,b,times,duration)
    temporal,_=temporal_predictions(ng,internal[CONTROL],dc,pc,pb,b,events,times,duration)
    experts=[internal[n] for n in (DC,BOTH,STABLE,BP[0],CH)]+[qc[QC_NEW[0]],temporal[QD03]]
    profiles=harmonic_profiles(dc,times,duration) if battery=="R-B.1" else None
    context,_=contextual_predictions(ng,temporal[QD02],experts,dc,pc,pb,b,events,times,duration,profiles)
    if battery=="R-B.2":
        context.update(complementary_predictions(ng,context[PRIMARY],internal,dc,pc,energy,times,duration,a.silence_db))
    outputs={}
    for name,pred in context.items():
        full=annotate_extensions(ng,pred,dc,roll,times)
        if len(full)!=len(pred) or any(ng.project_chord(x["chord"])!=y["chord"] or x["start"]!=y["start"] or x["end"]!=y["end"] for x,y in zip(full,pred)):
            raise ValueError("Extension projection changed family prediction")
        outputs[name]=(pred,full)
    if battery=="R-C":
        profiles={"dc":dc,"pc":pc,"bass":b,"pb":pb,"energy":energy,"times":times,
                  "notes":events,"silence_db":float(a.silence_db),
                  "streams":[context[PRIMARY],internal[DC],internal[BP[0]],internal[CH]]}
        outputs={PRIMARY:outputs[PRIMARY]}
    return outputs,profiles,duration,hit


def frozen_counts(dataset,ng,idmt,er,e,pred,full,duration):
    from types import SimpleNamespace
    captured=[]
    def evaluator(ref,prediction):
        captured.append((ref,prediction))
        return er.evaluate_transitions(ref,prediction)
    if dataset=="guitarset":
        ref,expected=ng.load_guitarset_reference(e,"performed")
        counts=ng.compact_eval(e,pred,duration)[0]
        expanded=ng.expanded_counts(ref,full,duration)[0]
        counts["exact_duration"]=expanded.get("supported_seconds",0.)
        counts["exact_correct"]=expanded.get("exact_correct_seconds",0.)
        return counts,expected,pred,float(ref["duration"])
    if dataset=="idmt":
        ref,_,_,_=idmt.parse(e["ref_path"],e["duration"])
        raw=idmt.counts(ref,pred,full,evaluator)
        counts={"harmonic":raw.get("family",0.),"chord_correct":raw.get("family_ok",0.),
                "exact_duration":raw.get("exact",0.),"exact_correct":raw.get("exact_ok",0.)}
        # Retain the official IDMT numerator/denominator names for computing its metrics.
        counts.update({"idmt:"+k:v for k,v in raw.items()})
        prefix="harmonic" if "harmonic_matched" in raw else "transition"
        for key in ("expected","predicted","matched"):
            counts["transition_"+key]=raw.get(prefix+"_"+key,0)
            counts["temporal_"+key]=raw.get("temporal_"+key,0)
    else:
        counts=rwc_counts(ng,SimpleNamespace(evaluate_transitions=evaluator),e["segments"],pred,full,float(e["duration"]))
    if len(captured)!=1:
        raise ValueError("Expected exactly one official transition evaluation")
    return counts,*captured[0],float(e["duration"])


def control_metrics(dataset,ng,idmt,c):
    if dataset=="idmt":
        m=idmt.metrics({k[5:]:v for k,v in c.items() if k.startswith("idmt:")})
        out={k:m[k] for k in METRICS}
    elif dataset=="guitarset":
        out={k:ng.harmony_metrics(c)[k] for k in METRICS}
    else:
        out=external_metrics(c)
    out["exact_chord_accuracy"]=pct(c.get("exact_correct",0.),c.get("exact_duration",0.))
    return out


def eligible_events(er,reference,stream):
    tol=er.TRANSITION_TOLERANCE
    regions=er.annotated_regions(reference)
    return [e for e in er.extract_transitions(stream)
            if any(a+tol<=e["time"]<=z-tol for a,z in regions)]


def match_pairs(left,right,tol,eps,harmonic=False):
    groups=defaultdict(lambda:([],[]))
    for side,events in enumerate((left,right)):
        for i,e in enumerate(events):
            groups[(e["from"],e["to"]) if harmonic else None][side].append(i)
    matches=[]
    for li,ri in groups.values():
        n,m=len(li),len(ri)
        scores=[[(0,0.)]*(m+1) for _ in range(n+1)]
        moves=[bytearray(m+1) for _ in range(n+1)]
        for i in range(1,n+1):
            for j in range(1,m+1):
                best,move=scores[i-1][j],1
                if scores[i][j-1]>best:
                    best,move=scores[i][j-1],2
                delta=abs(left[li[i-1]]["time"]-right[ri[j-1]]["time"])
                if delta<=tol+eps:
                    count,cost=scores[i-1][j-1]
                    candidate=count+1,cost-delta
                    if candidate>=best:
                        best,move=candidate,3
                scores[i][j],moves[i][j]=best,move
        i,j=n,m
        while i and j:
            move=moves[i][j]
            if move==3:
                matches.append((li[i-1],ri[j-1])); i-=1; j-=1
            elif move==1:
                i-=1
            else:
                j-=1
    return matches


def load_ra_entries(args,ng,idmt,dataset):
    from evaluate_guitarset import get_reference_path
    if dataset=="guitarset":
        entries=ng.m1_entries(ng.load_json(ng.MANIFEST_PATH))
        jams=defaultdict(list)
        for p in ng.DATASET_DIR.rglob("*.jams"):
            jams[p.stem].append(p)
        for e in entries:
            e["audio_path"]=ng.DATASET_DIR/e["audio"]
            e["ref_path"]=get_reference_path(e,"performed")
            if len(jams[e["id"]])!=1: raise ValueError("Expected one JAMS: "+e["id"])
            e["jams_path"]=jams[e["id"]][0]
            e["group"]="development_00_03" if e["player"] in ng.PARTITIONS["development_00_03"] else "former_holdout_04_05"
            e["style_group"]=e["style"]
        root=ng.DATASET_DIR/"ablation"
        expected=180
    elif dataset=="idmt":
        entries,audit=idmt.audit(args.idmt_root)
        known={"acoustic_pickup/fast/rock_blues/audio/rock_3_115BPM.wav","Career SG/fast/rock_blues/audio/rock_1_120BPM.wav"}
        issues={str(x[0]).replace("\\","/") for x in audit["issues"]}
        if issues!=known or set(audit["unknown_label_seconds"])-idmt.AMBIGUOUS_LABELS:
            raise ValueError("IDMT audit changed; inspect before proceeding: "+str(audit["issues"]))
        if not args.allow_missing:
            raise ValueError("Use --allow-missing to acknowledge the two previously reviewed IDMT exclusions")
        for e in entries:
            e["audio_path"],e["ref_path"]=e["audio"],e["ref"]
            e["group"]="external_IDMT_previously_evaluated"
            e["style_group"]=e["genre"]
        root=args.idmt_root.parent.parent/"ablation"
        expected=505
    else:
        root=args.rwc_root.resolve()/"ablation"
        entries=rwc_entries(args.rwc_root)
        alignment=json.loads((root/"alignment.json").read_text(encoding="utf-8-sig"))
        if alignment["version"]!=RWC_ALIGNMENT_VERSION or alignment["flags"] or alignment["zero_lag_frozen"] is not True or not args.confirm_rwc_alignment:
            raise ValueError("Use the reviewed Q-G.2 zero-lag alignment report and --confirm-rwc-alignment")
        tracks={r["id"]:r for r in alignment["tracks"]}
        if len(tracks)!=100: raise ValueError("Incomplete RWC alignment")
        for e in entries:
            t=tracks[e["id"]]
            if t["reference_sha256"]!=e["ref_sha256"] or abs(t["duration"]-e["duration"])>1e-6:
                raise ValueError("RWC input changed since reviewed alignment")
            e["sha256"]=t["audio_sha256"]
            e["audio_path"],e["ref_path"]=e["audio"],e["reference"]
            e["group"]="RWC_previously_evaluated"
            e["style_group"]="pop"
        expected=100
    if len(entries)!=expected: raise ValueError("Frozen dataset count changed: "+dataset)
    if args.smoke:
        if args.battery=="R-C" and dataset!="rwc":
            if dataset=="guitarset":
                groups=defaultdict(list)
                for e in entries: groups[(e["player"],e["id"].split("_")[1].split("-")[0])].append(e)
                entries=[v[0] for (player,prog),v in sorted(groups.items())
                         if prog in ("BN1","Funk2","Jazz3")]
            else:
                groups=defaultdict(list)
                for e in entries: groups[rc_piece(e)].append(e)
                names=sorted(groups)
                entries=[groups[names[i*len(names)//9]][0] for i in range(9)]
        else:
            entries=[entries[0],entries[12]] if dataset=="idmt" else entries[:1]
    inputs=[]
    for e in entries:
        sha=digest(e["audio_path"])
        if dataset!="idmt" and sha!=e["sha256"]:
            raise ValueError("Audio hash mismatch: "+e["id"])
        e["sha"]=sha
        inputs.append([e["id"],sha,digest(e["ref_path"]),digest(e["jams_path"]) if dataset=="guitarset" else None])
    return entries,root,inputs


def measure_events(er,ref,pred,counts):
    left,right=eligible_events(er,ref,ref),eligible_events(er,ref,pred)
    tol,eps=er.TRANSITION_TOLERANCE,er.EPSILON
    pairs={k:match_pairs(left,right,tol,eps,k=="harmonic") for k in ("harmonic","temporal")}
    n,m,h,t=len(left),len(right),len(pairs["harmonic"]),len(pairs["temporal"])
    if (n,m,h,t)!=(counts["transition_expected"],counts["transition_predicted"],counts["transition_matched"],counts["temporal_matched"]):
        raise ValueError("Event matching disagrees with frozen evaluator")
    out={"expected":n,"detected":m,"matched_harmonic":h,"matched_temporal":t,
         "missed_harmonic":n-h,"extra_harmonic":m-h,"missed_temporal":n-t,"extra_temporal":m-t}
    return out,left,{k:{i for i,j in v} for k,v in pairs.items()}


def paired_duration(ng,ref,base,pred,duration,bc,vc):
    cuts=ng.m1_boundaries(duration,ref,base,pred)
    mid=[(a+z)/2 for a,z in zip(cuts,cuts[1:])]
    truth=ng.label_values(ref,mid,"U")
    b=ng.label_values(base,mid,"N")
    p=ng.label_values(pred,mid,"N")
    allowed=set(ng.M1_CHORDS)
    eligible=old=new=fix=loss=0.
    for a,z,r,x,y in zip(cuts,cuts[1:],truth,b,p):
        if r not in allowed: continue
        d=z-a; eligible+=d
        old+=d*(r==x); new+=d*(r==y)
        fix+=d*(r!=x and r==y); loss+=d*(r==x and r!=y)
    if max(abs(eligible-bc["harmonic"]),abs(eligible-vc["harmonic"]),abs(old-bc["chord_correct"]),abs(new-vc["chord_correct"]))>.05:
        raise ValueError("Paired family eligibility differs from official evaluator")
    return {"corrected_seconds":fix,"regressed_seconds":loss}


def candidate_diagnostic(er,ref,left,baseline,profiles):
    regions=er.annotated_regions(ref)
    tol,eps=er.TRANSITION_TOLERANCE,er.EPSILON
    out={}
    for name,profile in profiles.items():
        peaks=[{"time":float(t)} for t in profile["peaks"] if any(a+tol<=t<=z-tol for a,z in regions)]
        found={i for i,j in match_pairs(left,peaks,tol,eps)}
        out[name]={"expected":len(left),"peaks":len(peaks),"matched":len(found),
                   "baseline_temporal_misses_covered":len(found-baseline)}
    return out


def summarize_rb(dataset,ng,idmt,rows,battery="R-B.1"):
    summary={}
    for name in (PRIMARY,*BATTERIES[battery][0]):
        v=[r["variants"][name] for r in rows]
        counts=sum_counts(x["counts"] for x in v)
        ev=sum_counts(x["events"] for x in v)
        for mode in ("harmonic","temporal"):
            ev[mode+"_precision"]=pct(ev["matched_"+mode],ev["detected"])
            ev[mode+"_recall"]=pct(ev["matched_"+mode],ev["expected"])
        metrics=control_metrics(dataset,ng,idmt,counts)
        summary[name]={"metrics":metrics,"events":ev,"paired":sum_counts(x["paired"] for x in v)}
        if battery in ("R-B.2","R-C"):
            nc=sum_counts(x["no_chord"] for x in v)
            summary[name]["no_chord"]={"counts":nc,"metrics":no_chord_metrics(nc)}
        baseline=summary[PRIMARY]["metrics"]
        summary[name]["delta_pp"]={k:metrics[k]-baseline[k] if metrics[k] is not None and baseline[k] is not None else None for k in metrics}
    candidates={}
    for name in ("cosine","tonal","multiscale") if battery=="R-B.1" else ():
        c=sum_counts(r["candidates"][name] for r in rows)
        c.update(precision=pct(c["matched"],c["peaks"]),recall=pct(c["matched"],c["expected"]),
                 temporal_f1=pct(2*c["matched"],c["expected"]+c["peaks"]))
        candidates[name]=c
    return {"recordings":len(rows),"variants":summary,"candidate_diagnostics":candidates}


def run_rb(args,ng,idmt,er,workers,chordino,env,dataset):
    entries,root,inputs=load_ra_entries(args,ng,idmt,dataset)
    battery=args.battery
    modes,config=BATTERIES[battery]
    seal={"version":VERSION,"battery":battery,"dataset":dataset,"smoke":args.smoke,"environment":env,"inputs_sha":signature(inputs),"config":config}
    sig=signature(seal)
    folder=root/sig/("smoke" if args.smoke else "full")/battery
    cp=folder/"checkpoints"
    cp.mkdir(parents=True,exist_ok=True)
    cache_sig=hashlib.sha256(("raw-cqt-v1"+env["aria.py"]+inspect.getsource(ng.raw_features)+"".join(env["core_versions"])).encode()).hexdigest()[:16]
    cache=ng.DATASET_DIR/"ablation"/"raw_features"/cache_sig if dataset=="guitarset" else folder/"temporary_features"
    engine_cache=None if args.no_engine_cache else root/"ra_engine_cache"
    compact_cache=None if dataset=="guitarset" else root/"r_compact_features"
    if dataset=="guitarset": print("Feature cache:",cache)
    print(f"{VERSION} | {dataset} | {len(entries)} recordings | {1+len(modes)} configurations | {battery}")
    print("Reports:",folder,flush=True)
    rows=[]
    start=time.monotonic()
    hits=0
    for i,e in enumerate(entries,1):
        path=cp/(signature(e["id"])+".json")
        if path.exists():
            row=json.loads(path.read_text(encoding="utf-8"))
            if row.get("signature")!=sig or row["id"]!=e["id"]: raise ValueError("Checkpoint mismatch")
            status="resumed"
        else:
            try:
                if digest(e["audio_path"])!=e["sha"] or digest(e["ref_path"])!=inputs[i-1][2] or ("jams_path" in e and digest(e["jams_path"])!=inputs[i-1][3]):
                    raise ValueError("Input changed during run: "+e["id"])
                outputs,profiles,duration,hit=frozen_rb_audio(ng,idmt,workers,chordino,e,env,cache,engine_cache,compact_cache,args.keep_compact_features,battery)
                hits+=int(hit)
                variants={}
                for name,(pred,full) in outputs.items():
                    counts,ref,official_pred,d=frozen_counts(dataset,ng,idmt,er,e,pred,full,duration)
                    events,left,matched=measure_events(er,ref,official_pred,counts)
                    if name==PRIMARY:
                        bc,br,bp,bl,bm=counts,ref,official_pred,left,matched
                        candidates=candidate_diagnostic(er,ref,left,matched["temporal"],profiles) if profiles is not None else {}
                    elif left!=bl or ref!=br:
                        raise ValueError("Reference changed between configurations")
                    paired=paired_duration(ng,ref,bp,official_pred,d,bc,counts)
                    for mode in ("harmonic","temporal"):
                        paired["recovered_"+mode]=len(matched[mode]-bm[mode])
                        paired["regressed_"+mode]=len(bm[mode]-matched[mode])
                    variants[name]={"counts":counts,"events":events,"paired":paired}
                    if battery=="R-B.2":
                        nc=no_chord_diagnostic(ng,ref,official_pred,bp,d)
                        if abs(nc["reference_chord_seconds"]-counts["harmonic"])>.05: raise ValueError("N diagnostic family eligibility mismatch")
                        variants[name]["no_chord"]=nc
                row={"signature":sig,"id":e["id"],"group":e["group"],"style":e["style_group"],
                     "capture":e.get("capture",""),"variants":variants,"candidates":candidates}
                write_json(path,row)
                status="cached engines" if hit else "evaluated"
            finally:
                if dataset!="guitarset" and cache.exists(): shutil.rmtree(cache)
        rows.append(row)
        print(f"[{i}/{len(entries)}] {e['id']} | {status}",flush=True)
    overall=summarize_rb(dataset,ng,idmt,rows,battery)
    groups={g:summarize_rb(dataset,ng,idmt,[r for r in rows if r["group"]==g],battery) for g in sorted({r["group"] for r in rows})}
    detail={field:{v:summarize_rb(dataset,ng,idmt,[r for r in rows if r[field]==v],battery)
                   for v in sorted({r[field] for r in rows if r[field]})} for field in ("style","capture")}
    reproduction={}
    if not args.smoke:
        for g,h in HISTORY[dataset].items():
            s=(overall if g=="all" else groups[g])["variants"][PRIMARY]
            reproduction[g]={"metrics":{k:s["metrics"][k] is not None and abs(s["metrics"][k]-v)<.01 for k,v in h["metrics"].items()},
                             "events":{k:s["events"][k]==v for k,v in h["events"].items()}}
    verified=bool(reproduction) and all(all(x.values()) for v in reproduction.values() for x in v.values())
    report={"version":VERSION,"battery":battery,"signature":sig,"dataset":dataset,"smoke":args.smoke,"primary":PRIMARY,
            "environment":env,"input_signature":seal["inputs_sha"],"config":config,"overall":overall,"groups":groups,"breakdowns":detail,
            "control_reproduction":reproduction,"control_verified":verified,
            "protocol":{"input":"Frozen QE-02 upstream. Audio-only, no learned parameters or annotation-derived boundary candidates. Same official 250ms tolerance.",
                        "intervention":"All variants alter only the transition cost in the QE joint decoder. PEAKS additionally makes multiscale maxima available as cuts. QD harmonic/N mask is fixed; chord labels may change indirectly when segmentation changes.",
                        "profiles":"Left/right normalized chroma at 200ms for cosine and tonal distance; local median/90th percentile scaling with fixed floors; multiscale tonal novelty combines max/median at 120/240/480ms. Heuristic adaptation, not a reproduction of a published method. 50ms interpolated grid does not imply 50ms native model resolution.",
                        "candidates":"Standalone peak matching is time-only, includes N transitions, not harmonic F1 and not a deployed decoder. Miss coverage is paired on reference event indices.",
                        "metrics":"Same frozen evaluation. Exact chord accuracy ignores inversion. Paired recovery and regression use independently optimized one-to-one matches to reference events; they describe changes in matches, not causal attribution.",
                        "independence":"Every dataset has already been evaluated. No new independent validation.",
                        "storage":"No per-event predictions saved in reports. Optional reusable local compressed features; exclude caches from Git."},
            "elapsed_seconds":round(time.monotonic()-start,2),"engine_cache_hits_this_run":hits}
    if battery=="R-B.2":
        report["protocol"].update(
            intervention="Each variant starts from unmodified QE-02. Recover-N changes only N regions; Reject-N changes only predicted chords to N; BIDIR combines those two disjoint edits; PERSISTENT changes only supported harmonic labels, keeping N fixed. No R-B.1 result is used.",
            profiles="Audio-derived sustained evidence from Deep Chroma, Basic Pitch, Chordino and ARIA energy, with fixed exploratory thresholds and no fit to the reference. N is a no-chord label, not necessarily physical silence.",
            candidates="No standalone novelty/peak experiment in R-B.2. N diagnostics use only projected supported family and N reference regions; unknown/unsupported intervals are excluded.",
            limits="Different recording conditions may change energy and note-estimation reliability. No claim that a quiet frame is sufficient evidence of no chord.")
    write_json(folder/"ablation.json",report)
    event_fields=("expected","detected","matched_harmonic","matched_temporal","missed_harmonic","extra_harmonic","missed_temporal","extra_temporal")
    pair_fields=("recovered_harmonic","regressed_harmonic","recovered_temporal","regressed_temporal","corrected_seconds","regressed_seconds")
    fields=["id","group","style","capture","configuration",*METRICS,"exact_chord_accuracy",*event_fields,*pair_fields]
    if battery=="R-B.2":
        nc_fields=("N_recall","N_precision","N_f1","false_N_rate","false_chord_rate")
        fields+=list(nc_fields)
    with (folder/"per_recording.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        for r in rows:
            for name,v in r["variants"].items():
                w.writerow({**{k:r[k] for k in ("id","group","style","capture")},"configuration":name,
                            **control_metrics(dataset,ng,idmt,v["counts"]),**v["events"],**v["paired"],**(no_chord_metrics(v["no_chord"]) if battery=="R-B.2" else {})})
    def show(v): return "N/A" if v is None else f"{v:.4f}"
    for g,s in [*groups.items(),("all",overall)] if len(groups)>1 else [("all",overall)]:
        print("\n"+dataset+" | "+g+" | "+str(s["recordings"])+" recordings")
        for name,v in s["variants"].items():
            print(name," | ".join(k+": "+show(m) for k,m in v["metrics"].items()))
            if name!=PRIMARY:
                print("  delta chord:",show(v["delta_pp"]["chord_accuracy"]),"pp | delta harmonic F1:",show(v["delta_pp"]["transition_f1"]),
                      "pp | delta temporal F1:",show(v["delta_pp"]["temporal_f1"]),"pp | paired:",json.dumps(v["paired"],separators=(",",":")))
            if battery=="R-B.2":
                print("  N diagnostics:",json.dumps(v["no_chord"],separators=(",",":")))
        if battery=="R-B.1":
            print("Candidate diagnostics:",json.dumps(s["candidate_diagnostics"],separators=(",",":")))
    print("Control reproduction:",json.dumps(reproduction,separators=(",",":")) if reproduction else "smoke only; not aggregate verification")
    print("Elapsed seconds:",report["elapsed_seconds"])
    print("Report bytes:",(folder/"ablation.json").stat().st_size)
    print("Reports:",folder,flush=True)
    if not args.smoke and not verified:
        raise RuntimeError("Frozen QE-02 reproduction failed; do not interpret results. Checkpoints retained.")
    if not args.keep_checkpoints: shutil.rmtree(cp)


def rc_piece(e):
    import re
    return re.sub(r"_\d+BPM$", "", Path(e["audio_path"]).stem, flags=re.I).casefold()


def rc_fold_group(dataset,e):
    if dataset=="guitarset":
        return e["id"].split("_")[1].split("-")[0]
    return rc_piece(e) if dataset=="idmt" else e["id"]


def rc_groups(entries):
    maps={}
    for dataset,items in entries.items():
        names=sorted({rc_fold_group(dataset,e) for e in items})
        maps[dataset]={g:i%RC_CONFIG["folds"] for i,g in enumerate(names)}
    return maps


def rc_fold(dataset,e,maps):
    if dataset=="rwc": return ("rwc",)
    progress=maps[dataset][rc_fold_group(dataset,e)]
    if dataset=="idmt": return ("idmt",progress)
    return ("guitarset",int(e["player"])//2,progress)


def rc_train_ids(fold,entries,maps):
    allowed=[]
    for dataset in ("guitarset","idmt"):
        for e in entries[dataset]:
            if dataset=="guitarset" and e["player"] not in ("00","01","02","03"): continue
            f=rc_fold(dataset,e,maps)
            if fold[0]==dataset:
                if dataset=="idmt" and f[1]==fold[1]: continue
                if dataset=="guitarset" and (f[1]==fold[1] or f[2]==fold[2]): continue
            allowed.append((dataset,e["id"]))
    return allowed


class RCSegments:
    names=("is_N","log_duration","N_log_duration","dc_mass","bp_mass","dc_cosine",
           "bp_cosine","dc_relative","bp_relative","bass_root","bp_lowest_root",
           "dc_variability","bp_activity","quietness","N_quietness","N_bp_activity",
           "vote_QE","vote_DC","vote_BP","vote_CH","dc_boundary_contrast","bp_boundary_contrast")

    def __init__(self,ng,data,duration):
        import numpy as np
        self.labels=(*ng.M1_CHORDS,"N")
        self.duration=float(duration)
        self.streams=data["streams"]
        self.base_cuts=np.array(ng.m1_boundaries(duration,self.streams[0]),dtype=float)
        times=np.asarray(data["times"],dtype=float)
        if len(times)<2 or duration<=0 or not np.all(np.diff(times)>0):
            raise ValueError("Invalid R-C audio time grid")
        self.cuts=np.array(sorted(set(ng.m1_boundaries(duration,*self.streams))|
                                  set(np.arange(0,duration,RC_CONFIG["grid_seconds"]).tolist())),dtype=float)
        # Collapse near-duplicate cuts; retain exact QE endpoints for the fixed experiment separately.
        self.cuts=self.cuts[np.r_[True,np.diff(self.cuts)>1e-6]]
        if self.cuts[-1]<duration: self.cuts[-1]=duration
        self.L=len(self.labels)
        self.template=np.zeros((self.L,12))
        self.root=np.zeros_like(self.template)
        for i,label in enumerate(self.labels[:-1]):
            root=ng.M1_NOTES.index(label[:-1] if label.endswith("m") else label)
            self.template[i,[(root+x)%12 for x in (0,3 if label.endswith("m") else 4,7)]]=1.
            self.root[i,root]=1.
        def chroma(x):
            x=np.maximum(np.asarray(x,dtype=float),0.)
            if x.shape!=(12,len(times)) or not np.isfinite(x).all():
                raise ValueError("R-C chroma shape or finite-value error")
            return x
        dc,pc,b,pb=map(chroma,(data["dc"],data["pc"],data["bass"],data["pb"]))
        def unit(x,p):
            return x/np.maximum(np.linalg.norm(x,ord=p,axis=0),1e-12)
        dm=self.template@unit(dc,1); pm=self.template@unit(pc,1)
        ds=self.template@unit(dc,2)/np.sqrt(3); ps=self.template@unit(pc,2)/np.sqrt(3)
        dr=ds-np.max(ds[:-1],axis=0); pr=ps-np.max(ps[:-1],axis=0)
        dr[-1]=0; pr[-1]=0
        en=np.asarray(data["energy"],dtype=float).reshape(-1)
        if not len(en) or not np.isfinite(en).all(): raise ValueError("R-C invalid energy")
        quiet=np.clip((float(data["silence_db"])-en[np.minimum(np.arange(len(times)),len(en)-1)])/30,-1,1)
        active=(pc.max(axis=0)>1e-12).astype(float)
        # Integrate piecewise-constant frame evidence over time, including exact audio end.
        ends=np.minimum(np.r_[times[1:],duration],duration)
        keep=times<duration
        self.edges=np.r_[times[keep],duration]
        weights=ends[keep]-times[keep]
        self.prefix=[]
        N=np.zeros((self.L,1)); N[-1]=1
        repeat=lambda x: np.broadcast_to(x,(self.L,len(times)))
        values=[dm,pm,ds,ps,dr,pr,self.root@unit(b,1),self.root@unit(pb,1),
                ds**2,repeat(active),repeat(quiet),N*quiet,N*active]
        for v in values:
            self.prefix.append(np.c_[np.zeros(self.L),np.cumsum(v[:,keep]*weights,axis=1)].T)
        self.dc=dc[:,keep]; self.pc=pc[:,keep]
        self.label_index={v:i for i,v in enumerate(self.labels)}
        # Independent stream votes use exact boundaries, not interpolation of labels.
        self.votes=[]
        for stream in self.streams:
            cuts=np.array(ng.m1_boundaries(duration,stream))
            seq=ng.label_values(stream,(cuts[:-1]+cuts[1:])/2,"N")
            one=np.zeros((len(cuts)-1,self.L))
            for i,v in enumerate(seq):
                if v in self.label_index: one[i,self.label_index[v]]=1
            self.votes.append((cuts,np.vstack((np.zeros(self.L),np.cumsum(one*np.diff(cuts)[:,None],axis=0)))))
        self.lattice_prefix=self.integrals(self.cuts)

    def integrals(self,t):
        import numpy as np
        def interpolate(edges,v):
            t1=np.clip(t,0,self.duration)
            i=np.clip(np.searchsorted(edges,t1,side="right")-1,0,len(edges)-2)
            a=((t1-edges[i])/np.maximum(edges[i+1]-edges[i],1e-12))[:,None]
            return v[i]+a*(v[i+1]-v[i])
        return np.stack([interpolate(self.edges,v) for v in self.prefix]+
                        [interpolate(edges,v) for edges,v in self.votes],axis=-1)

    def make(self,a,z,pa,pz):
        import numpy as np
        d=np.maximum(z-a,1e-8)
        m=(pz-pa)/d[:,None,None]
        N=np.broadcast_to((np.arange(self.L)==self.L-1)[None,:],m.shape[:2]).astype(float)
        log=np.broadcast_to(np.log1p(d)[:,None],N.shape)
        stability=np.sqrt(np.maximum(m[:,:,8]-m[:,:,2]**2,0))
        # Local acoustic evidence before and after the proposed boundary.
        def flank(x):
            i=np.clip(np.searchsorted(self.edges,x,side="right")-1,0,self.dc.shape[1]-1)
            return self.dc[:,i].T,self.pc[:,i].T
        dl,pl=flank(a-.12); dr,pr=flank(z+.12)
        d0,p0=flank(a+.06); d1,p1=flank(z-.06)
        def contrast(outside_left,inside_left,outside_right,inside_right):
            def normalize(v): return v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-12)
            return (normalize(inside_left)-normalize(outside_left)+
                    normalize(inside_right)-normalize(outside_right))@self.template.T/(2*np.sqrt(3))
        dc_edge=contrast(dl,d0,dr,d1)
        bp_edge=contrast(pl,p0,pr,p1)
        return np.stack([N,log,N*log,m[:,:,0],m[:,:,1],m[:,:,2],m[:,:,3],
                         m[:,:,4],m[:,:,5],m[:,:,6],m[:,:,7],stability,m[:,:,9],m[:,:,10],
                         m[:,:,11],m[:,:,12],m[:,:,13],m[:,:,14],m[:,:,15],m[:,:,16],
                         dc_edge,bp_edge],axis=-1)

    def features(self,a,z):
        import numpy as np
        a,z=np.asarray(a,dtype=float),np.asarray(z,dtype=float)
        return self.make(a,z,self.integrals(a),self.integrals(z))

    def lattice(self,starts,j):
        import numpy as np
        return self.make(self.cuts[starts],np.full(len(starts),self.cuts[j]),
                         self.lattice_prefix[starts],np.broadcast_to(self.lattice_prefix[j],self.lattice_prefix[starts].shape))


def rc_training(ng,model,ref,seed):
    import numpy as np
    rng=np.random.default_rng(seed)
    L=model.L
    cuts=model.cuts
    pairs=set()
    def snap(t):
        i=int(np.searchsorted(cuts,t))
        i=max(0,min(len(cuts)-1,i))
        return i-1 if i and abs(cuts[i-1]-t)<abs(cuts[i]-t) else i
    for stream in [*model.streams,ref]:
        for s in stream:
            a,z=snap(s["start"]),snap(s["end"])
            if z>a and cuts[z]-cuts[a]>=.14:
                if cuts[z]-cuts[a]>6:
                    for j in range(a,z,max(1,(z-a)//int(np.ceil((cuts[z]-cuts[a])/4)))):
                        k=min(z,int(np.searchsorted(cuts,cuts[j]+4,side="right")-1))
                        if k>j: pairs.add((j,k))
                else: pairs.add((a,z))
    lengths=np.array([.18,.36,.72,1.4,2.8,5.])
    for _ in range(120):
        a=int(rng.integers(0,len(cuts)-1))
        z=snap(cuts[a]+rng.choice(lengths))
        if z>a and cuts[z]-cuts[a]>=.14: pairs.add((a,z))
    pairs=sorted(pairs)
    if not pairs: return np.empty((0,len(model.names)),np.float32),np.empty(0),np.empty(0)
    # Reserve up to half of sampled spans for no-chord-containing regions when available.
    bounds=np.array(ng.m1_boundaries(model.duration,ref))
    labels=ng.label_values(ref,(bounds[:-1]+bounds[1:])/2,"U")
    one=np.zeros((len(labels),L))
    for i,v in enumerate(labels):
        if v in model.label_index: one[i,model.label_index[v]]=1
    pref=np.vstack((np.zeros(L),np.cumsum(one*np.diff(bounds)[:,None],axis=0)))
    def integ(t):
        i=np.clip(np.searchsorted(bounds,t,side="right")-1,0,len(bounds)-2)
        return pref[i]+one[i]*(t-bounds[i])[:,None]
    a,z=cuts[np.array(pairs).T]
    truth=(integ(z)-integ(a))/(z-a)[:,None]
    valid=np.flatnonzero(truth.sum(axis=1)>=.98)
    nvalid=valid[truth[valid,-1]>=.5]
    rest=valid[truth[valid,-1]<.5]
    cap=RC_CONFIG["training_spans_per_track"]
    nsel=rng.choice(nvalid,min(len(nvalid),cap//2),replace=False)
    rsel=rng.choice(rest,min(len(rest),cap-len(nsel)),replace=False)
    sel=np.r_[nsel,rsel].astype(int)
    if not len(sel): return np.empty((0,len(model.names)),np.float32),np.empty(0),np.empty(0)
    F=model.features(a[sel],z[sel]); Y=truth[sel]
    xs=[]; ys=[]; ws=[]
    for f,y in zip(F,Y):
        best=int(np.argmax(y)); negatives=np.argsort(f[:,5]+f[:,6]+f[:,16]+f[:,17]+f[:,19])[-5:]
        ids=sorted(set([best,L-1,int(rng.integers(L)),*map(int,negatives),*np.flatnonzero(y>.05)]))
        # Balanced candidate loss; positive mass and negative mass each receive half the weight.
        q=np.clip(y[ids],0,1)
        w=.5*q/max(q.sum(),1e-9)+.5*(1-q)/max((1-q).sum(),1e-9)
        xs.append(f[ids]); ys.append(q); ws.append(w)
    x=np.concatenate(xs).astype(np.float32)
    y=np.concatenate(ys); w=np.concatenate(ws); w/=w.sum()
    return x,y,w


def rc_fit(samples):
    import numpy as np
    from scipy.optimize import minimize
    from scipy.special import expit
    x=np.concatenate([v[0] for v in samples]); y=np.concatenate([v[1] for v in samples])
    w=np.concatenate([v[2] for v in samples]); w/=w.sum()
    if len(y)<50 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Insufficient or invalid segment training data")
    if not ((x[:,0]==1)&(y>.5)).any():
        raise ValueError("No positive N training examples")
    mean=np.average(x,axis=0,weights=w)
    std=np.sqrt(np.average((x-mean)**2,axis=0,weights=w)).clip(.05,None)
    X=np.c_[np.ones(len(x)),(x-mean)/std]
    ridge=RC_CONFIG["ridge"]
    def objective(beta):
        z=X@beta
        obj=float(w@(np.logaddexp(0,z)-y*z)+.5*ridge*(beta[1:]@beta[1:]))
        grad=X.T@(w*(expit(z)-y)); grad[1:]+=ridge*beta[1:]
        return obj,grad
    fit=minimize(objective,np.zeros(X.shape[1]),jac=True,method="L-BFGS-B",
                 options={"maxiter":RC_CONFIG["max_iterations"],"ftol":1e-9,"gtol":1e-6})
    if not fit.success or not np.isfinite(fit.x).all(): raise RuntimeError("R-C fit failed: "+str(fit.message))
    coef=fit.x[1:]/std
    return {"coef":coef.tolist(),"intercept":float(fit.x[0]-mean@coef),
            "training_rows":int(len(y)),"iterations":int(fit.nit),"objective":float(fit.fun),
            "positive_N_rows":int(((x[:,0]==1)&(y>.5)).sum())}


def rc_decode(model,fit,mode):
    import numpy as np
    from scipy.special import expit
    coef=np.array(fit["coef"]); intercept=fit["intercept"]
    def scores(f): return expit(f@coef+intercept)
    def merge(parts):
        result=[]
        for a,z,l in parts:
            if z<=a: continue
            name=model.labels[l]
            if result and result[-1]["chord"]==name:
                result[-1]["end"]=float(z)
            else: result.append({"start":float(a),"end":float(z),"chord":name})
        return result
    if mode==RC_MODES[0]:
        a,z=model.base_cuts[:-1],model.base_cuts[1:]
        return merge(zip(a,z,np.argmax(scores(model.features(a,z)),axis=1)))
    cuts=model.cuts; L=model.L; K=len(cuts)
    anchored=mode==RC_MODES[2]
    switch=RC_CONFIG["anchored_switch_cost" if anchored else "switch_cost"]
    value=np.full((K,L),-np.inf); incoming=value.copy(); incoming[0]=0.
    prev=np.zeros((K,L),dtype=np.int16); origin=np.zeros((K,L),dtype=np.int32)
    dest=np.arange(L); transition=-switch*(dest[:,None]!=dest[None,:])
    for j in range(1,K):
        lo=int(np.searchsorted(cuts,cuts[j]-RC_CONFIG["max_span"],side="left"))
        hi=int(np.searchsorted(cuts,cuts[j]-RC_CONFIG["min_span"],side="right"))
        starts=np.arange(lo,min(j,hi))
        if not len(starts) or j==K-1:
            starts=np.unique(np.r_[starts,j-1]).astype(int)
        f=model.lattice(starts,j)
        s=scores(f)
        if anchored: s+=RC_CONFIG["anchor"]*f[:,:,16]
        v=incoming[starts]+(cuts[j]-cuts[starts])[:,None]*s
        best=np.argmax(v,axis=0)
        value[j]=v[best,dest]; origin[j]=starts[best]
        x=value[j,:,None]+transition
        prev[j]=np.argmax(x,axis=0); incoming[j]=x[prev[j],dest]
    l=int(np.argmax(value[-1])); j=K-1; parts=[]
    if not np.isfinite(value[j,l]): raise ValueError("No legal R-C decoding path")
    while j:
        i=int(origin[j,l]); parts.append((cuts[i],cuts[j],l))
        if i>=j: raise ValueError("Invalid R-C backtracking")
        l=int(prev[i,l]); j=i
    return merge(reversed(parts))


def rc_save_npz(path,**data):
    import numpy as np
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp,**data); tmp.replace(path)


def rc_evaluate(ng,idmt,er,dataset,e,base,outputs,duration,sig):
    variants={}
    for name,(pred,full) in outputs.items():
        counts,ref,official_pred,d=frozen_counts(dataset,ng,idmt,er,e,pred,full,duration)
        events,left,matched=measure_events(er,ref,official_pred,counts)
        if name==PRIMARY: bc,br,bp,bl,bm=counts,ref,official_pred,left,matched
        elif left!=bl or br!=ref: raise ValueError("R-C reference changed")
        paired=paired_duration(ng,ref,bp,official_pred,d,bc,counts)
        for m in ("harmonic","temporal"):
            paired["recovered_"+m]=len(matched[m]-bm[m])
            paired["regressed_"+m]=len(bm[m]-matched[m])
        nc=no_chord_diagnostic(ng,ref,official_pred,bp,d)
        if abs(nc["reference_chord_seconds"]-counts["harmonic"])>.05: raise ValueError("R-C N eligibility mismatch")
        variants[name]={"counts":counts,"events":events,"paired":paired,"no_chord":nc}
    return {"signature":sig,"id":e["id"],"group":e["group"],"style":e["style_group"],
            "capture":e.get("capture",""),"variants":variants,"candidates":{}}


def run_rc(args,ng,idmt,er,workers,chordino,env,datasets):
    import numpy as np
    start=time.monotonic()
    entries={}; roots={}; inputs={}
    for ds in dict.fromkeys(("guitarset","idmt",*datasets)):
        entries[ds],roots[ds],inputs[ds]=load_ra_entries(args,ng,idmt,ds)
    maps=rc_groups(entries)
    seal={"version":VERSION,"config":RC_CONFIG,"environment":env,"smoke":args.smoke,
          "inputs":{ds:signature(v) for ds,v in inputs.items()},"datasets":datasets,"groups":maps}
    sig=signature(seal)
    work=roots["guitarset"]/sig/("smoke" if args.smoke else "full")/"R-C-work"
    work.mkdir(parents=True,exist_ok=True)
    print(f"{VERSION} | R-C | 4 configurations | training/evaluation by excluded groups")
    print("Temporary work:",work,flush=True)
    records={(ds,e["id"]):e for ds,items in entries.items() for e in items}
    input_records={(ds,v[0]):v for ds,items in inputs.items() for v in items}
    def verify_inputs(key,check_audio=False):
        e=records[key]; _,sha,ref,jams=input_records[key]
        if (check_audio and digest(e["audio_path"])!=sha) or digest(e["ref_path"])!=ref or ("jams_path" in e and digest(e["jams_path"])!=jams):
            raise ValueError("R-C input changed: "+str(key))
    cache_sig=hashlib.sha256(("raw-cqt-v1"+env["aria.py"]+inspect.getsource(ng.raw_features)+"".join(env["core_versions"])).encode()).hexdigest()[:16]
    def staged(key): return work/"evidence"/(signature(key)+".npz")
    folds={rc_fold(ds,e,maps) for ds in datasets for e in entries[ds]}
    train={f:rc_train_ids(f,entries,maps) for f in sorted(folds)}
    evalkeys={(ds,e["id"]) for ds in datasets for e in entries[ds]}
    trainkeys={k for v in train.values() for k in v}
    needed=evalkeys|trainkeys
    for i,key in enumerate(sorted(needed),1):
        ds,rid=key; e=records[key]; path=staged(key)
        verify_inputs(key,not path.exists())
        if path.exists():
            with np.load(path,allow_pickle=False) as z:
                if str(z["seal"])!=sig or str(z["key"])!=signature(key): raise ValueError("R-C checkpoint mismatch")
            status="resumed"
        else:
            cache=roots[ds]/"raw_features"/cache_sig if ds=="guitarset" else work/"temporary_features"
            compact=None if ds=="guitarset" else roots[ds]/"r_compact_features"
            try:
                outs,data,duration,hit=frozen_rb_audio(ng,idmt,workers,chordino,e,env,cache,
                    None if args.no_engine_cache else roots[ds]/"ra_engine_cache",compact,args.keep_compact_features,"R-C")
                base,full=outs[PRIMARY]
                if key in trainkeys:
                    _,ref,_,_=frozen_counts(ds,ng,idmt,er,e,base,full,duration)
                    features=RCSegments(ng,data,duration)
                    x,y,w=rc_training(ng,features,ref,(int(signature(key),16)+RC_CONFIG["random_seed"])%2**32)
                else: x,y,w=np.empty((0,len(RCSegments.names)),np.float32),np.empty(0),np.empty(0)
                arrays={k:np.asarray(data[k]) for k in ("dc","pc","bass","pb","energy","times","notes","silence_db")}
                rc_save_npz(path,seal=sig,key=signature(key),duration=duration,
                            streams=json.dumps(data["streams"],separators=(",",":")),full=json.dumps(full,separators=(",",":")),
                            x=x,y=y,w=w,**arrays)
                status="cached engines" if hit else "prepared"
            finally:
                if ds!="guitarset" and cache.exists(): shutil.rmtree(cache)
        if i==1 or i%10==0 or i==len(needed): print(f"[prepare {i}/{len(needed)}] {ds}/{rid} | {status}",flush=True)
    models={}
    for fold,keys in train.items():
        path=work/"models"/(signature(fold)+".json")
        ids={ds:[k for k in keys if k[0]==ds] for ds in ("guitarset","idmt")}
        if not all(ids.values()): raise ValueError("R-C fold lacks a training domain: "+str(fold))
        if path.exists():
            model=json.loads(path.read_text(encoding="utf-8"))
            if model["seal"]!=sig or model["train_signature"]!=signature(keys): raise ValueError("R-C model cache mismatch")
        else:
            sample=[]
            for ds,domain in ids.items():
                values=[]
                for k in domain:
                    with np.load(staged(k),allow_pickle=False) as z:
                        if len(z["y"]): values.append((z["x"],z["y"],z["w"]))
                if not values: raise ValueError("R-C training domain has no eligible examples")
                sample.extend((x,y,w/(2*len(values))) for x,y,w in values)
            model=rc_fit(sample)
            model.update(seal=sig,train_signature=signature(keys),fold=list(fold),
                         training_tracks={ds:len(v) for ds,v in ids.items()},
                         train_groups={ds:sorted({rc_fold_group(ds,records[k]) for k in v}) for ds,v in ids.items()},
                         train_players=sorted({records[k]["player"] for k in ids["guitarset"]}))
            write_json(path,model)
        models[fold]=model
        print("Model",fold,"| training tracks",model["training_tracks"],"| rows",model["training_rows"],flush=True)
    verified_all=True
    for ds in datasets:
        rows=[]
        folder=roots[ds]/sig/("smoke" if args.smoke else "full")/"R-C"
        for i,e in enumerate(entries[ds],1):
            key=(ds,e["id"]); fold=rc_fold(ds,e,maps)
            verify_inputs(key)
            if key in train[fold]: raise ValueError("R-C training/evaluation leakage")
            path=work/"evaluated"/(signature(key)+".json")
            if path.exists():
                row=json.loads(path.read_text(encoding="utf-8"))
                if row["signature"]!=sig or row["id"]!=e["id"]: raise ValueError("R-C result cache mismatch")
            else:
                with np.load(staged(key),allow_pickle=False) as z:
                    duration=float(z["duration"])
                    data={k:z[k] for k in ("dc","pc","bass","pb","energy","times","notes","silence_db")}
                    data["streams"]=json.loads(str(z["streams"]))
                    full=json.loads(str(z["full"]))
                base=data["streams"][0]
                outputs={PRIMARY:(base,full)}
                acoustic=RCSegments(ng,data,duration)
                roll=event_roll(data["notes"],data["times"])
                for mode in RC_MODES:
                    pred=rc_decode(acoustic,models[fold],mode)
                    if abs(pred[0]["start"])>1e-6 or abs(pred[-1]["end"]-duration)>1e-6:
                        raise ValueError("R-C prediction does not cover audio")
                    pred=ng.validate_segments(pred,duration)
                    extended=annotate_extensions(ng,pred,data["dc"],roll,data["times"])
                    if len(extended)!=len(pred) or any(ng.project_chord(x["chord"])!=y["chord"] for x,y in zip(extended,pred)):
                        raise ValueError("R-C extension projection changed family")
                    outputs[mode]=(pred,extended)
                row=rc_evaluate(ng,idmt,er,ds,e,base,outputs,duration,sig)
                row["fold"]=list(fold)
                write_json(path,row)
            rows.append(row)
            if i==1 or i%10==0 or i==len(entries[ds]): print(f"[evaluate {i}/{len(entries[ds])}] {ds}/{e['id']}",flush=True)
        overall=summarize_rb(ds,ng,idmt,rows,"R-C")
        groups={g:summarize_rb(ds,ng,idmt,[r for r in rows if r["group"]==g],"R-C") for g in sorted({r["group"] for r in rows})}
        reproduction={}
        if not args.smoke:
            for g,h in HISTORY[ds].items():
                s=(overall if g=="all" else groups[g])["variants"][PRIMARY]
                reproduction[g]={"metrics":{k:s["metrics"][k] is not None and abs(s["metrics"][k]-v)<.01 for k,v in h["metrics"].items()},
                                 "events":{k:s["events"][k]==v for k,v in h["events"].items()}}
        verified=bool(reproduction) and all(all(x.values()) for v in reproduction.values() for x in v.values())
        verified_all &= verified or args.smoke
        report={"version":VERSION,"battery":"R-C","signature":sig,"dataset":ds,"smoke":args.smoke,
                "primary":PRIMARY,"environment":env,"input_signatures":seal["inputs"],"config":RC_CONFIG,
                "overall":overall,"groups":groups,
                "breakdowns":{field:{v:summarize_rb(ds,ng,idmt,[r for r in rows if r[field]==v],"R-C") for v in sorted({r[field] for r in rows})} for field in ("style","capture")},
                "control_reproduction":reproduction,"control_verified":verified,
                "protocol":{"method":"Segment-level ridge logistic scoring, semi-Markov decoding; inspired by segmental chord recognition, not a jointly trained semi-CRF.",
                            "training":"Equal domain weight, per-recording normalized sample weights. GS excludes both evaluated player pair and progression fold; IDMT excludes piece stem fold across conditions; GS 04-05 and all RWC never used for training.",
                            "inference":"Audio-only candidates: fixed grid and QE/DC/BP/Chordino boundaries. No test-reference boundaries or labels passed to decoder. No-chord is a learned candidate, not a silence threshold.",
                            "limitations":"Prior batteries used these datasets, and pretrained Basic Pitch may overlap GuitarSet; out-of-fold results do not constitute independent validation. Exact extension decoding is unchanged.",
                            "storage":"Compact reports; resumable local evidence and metrics removed after successful completion unless --keep-checkpoints."},
                "feature_names":list(RCSegments.names),"folds":[v for f,v in models.items() if f[0]==ds],
                "elapsed_seconds":round(time.monotonic()-start,2)}
        write_json(folder/"ablation.json",report)
        fields=["id","group","style","capture","fold","configuration",*METRICS,"exact_chord_accuracy",
                "N_recall","N_precision","N_f1","false_N_rate","false_chord_rate",
                "corrected_seconds","regressed_seconds","recovered_harmonic","regressed_harmonic"]
        with (folder/"per_recording.csv").open("w",encoding="utf-8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
            for r in rows:
                for name,v in r["variants"].items():
                    w.writerow({**{k:r[k] for k in ("id","group","style","capture","fold")},"configuration":name,
                        **control_metrics(ds,ng,idmt,v["counts"]),**no_chord_metrics(v["no_chord"]),
                        **{k:v["paired"][k] for k in fields[-4:]}})
        def show(v): return "N/A" if v is None else f"{v:.4f}"
        for g,s in [*groups.items(),("all",overall)] if len(groups)>1 else [("all",overall)]:
            print("\n"+ds+" | "+g+" | "+str(s["recordings"])+" recordings")
            for name,v in s["variants"].items():
                print(name," | ".join(k+": "+show(m) for k,m in v["metrics"].items()))
                print("  N:", " | ".join(k+": "+show(m) for k,m in v["no_chord"]["metrics"].items()),
                      "| delta harmonic F1:",show(v["delta_pp"]["transition_f1"]),"pp")
        print("Control reproduction:",json.dumps(reproduction,separators=(",",":")) if reproduction else "smoke only")
        print("Report bytes:",(folder/"ablation.json").stat().st_size,"| Reports:",folder,flush=True)
    if not verified_all: raise RuntimeError("Frozen QE-02 reproduction failed. Do not interpret results; checkpoints retained.")
    if not args.keep_checkpoints: shutil.rmtree(work)
    print("R-C elapsed seconds:",round(time.monotonic()-start,2),flush=True)



def main():
    parser=argparse.ArgumentParser(description="R-B.1 harmonic novelty | R-B.2 complementary evidence | R-C learned segment decoder")
    parser.add_argument("--worker",choices=ENGINES,help=argparse.SUPPRESS)
    mode=parser.add_mutually_exclusive_group()
    for flag in ("full","smoke","doctor"):
        mode.add_argument("--"+flag,action="store_true")
    parser.add_argument("--battery",choices=tuple(BATTERIES),default="R-C")
    parser.add_argument("--dataset",choices=("both","guitarset","idmt","rwc","all"),default="both")
    parser.add_argument("--allow-missing",action="store_true")
    parser.add_argument("--confirm-rwc-alignment",action="store_true")
    parser.add_argument("--keep-checkpoints",action="store_true")
    parser.add_argument("--no-engine-cache",action="store_true")
    parser.add_argument("--keep-compact-features",action="store_true")
    parser.add_argument("--bp-python",default=str(BASE/".venv_aria_bp"/"Scripts"/"python.exe") if os.name=="nt" else sys.executable)
    parser.add_argument("--dc-python",default=str(BASE/".venv_aria_dc"/"Scripts"/"python.exe") if os.name=="nt" else sys.executable)
    parser.add_argument("--sonic-annotator",default=r"C:\Tools\SonicAnnotator\sonic-annotator.exe" if os.name=="nt" else "sonic-annotator")
    parser.add_argument("--idmt-root",type=Path,default=BASE/"aria_datasets"/"idmt_guitar"/"IDMT-SMT-GUITAR_V2"/"dataset4")
    parser.add_argument("--rwc-root",type=Path,default=RWC_ROOT)
    args=parser.parse_args()
    if args.worker:
        worker(args.worker); return
    if not (args.full or args.smoke or args.doctor):
        parser.error("Choose --smoke, --full or --doctor")
    datasets=("guitarset","idmt") if args.dataset=="both" else ("guitarset","idmt","rwc") if args.dataset=="all" else (args.dataset,)
    if not args.doctor and ("idmt" in datasets or args.battery=="R-C") and not args.allow_missing:
        parser.error("Use --allow-missing for the two previously reviewed IDMT exclusions")
    if not args.doctor and "rwc" in datasets and not args.confirm_rwc_alignment:
        parser.error("Use --confirm-rwc-alignment only with the reviewed Q-G.2 alignment report")
    workers={}
    try:
        info={}
        for n in ENGINES:
            if n=="chordino":
                chordino,info[n]=chordino_info(args.sonic_annotator)
            else:
                workers[n]=Worker(args.bp_python if n=="basicpitch" else args.dc_python,n)
                info[n]=workers[n].info
            print(n+": READY",flush=True)
        import aria_ablation_core as ng
        import evaluate_idmt as idmt
        import evaluate_aria_real as er
        import numpy as np
        import scipy
        import soundfile
        if ng.VERSION!="5.3-NG" or idmt.VERSION!="1.1-O":
            raise RuntimeError("Core or evaluator version mismatch")
        env={p:digest(BASE/p) for p in ("aria.py","aria_ablation_core.py","evaluate_guitarset.py","evaluate_aria_real.py","evaluate_idmt.py")}
        env["script"]=digest(__file__)
        env["core_versions"]=[ng.librosa.__version__,np.__version__,scipy.__version__,soundfile.__version__]
        env["engines"]=info
        for k,v in FROZEN_ENV.items():
            if env[k]!=v: raise RuntimeError("Frozen environment mismatch: "+k)
        if info!=FROZEN_ENGINES: raise RuntimeError("Frozen engine mismatch")
        if abs(er.TRANSITION_TOLERANCE-.25)>1e-9: raise RuntimeError("Official transition tolerance changed")
        if args.doctor:
            print(json.dumps(env,indent=2)); print(args.battery+" preflight OK"); return
        if args.battery=="R-C":
            run_rc(args,ng,idmt,er,workers,chordino,env,datasets)
        else:
            for dataset in datasets:
                run_rb(args,ng,idmt,er,workers,chordino,env,dataset)
    finally:
        for w in workers.values(): w.close()


if __name__=="__main__":
    main()
