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

VERSION = "8.0-RA"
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


def contextual_predictions(ng, base, experts, dc, pc, pb, bass, events, times, duration):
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
        spec=CONTEXT[mode]
        baseline_cuts=np.array(sorted({float(s[k]) for s in block for k in ("start","end")}))
        expert_cuts=sorted({float(s[k]) for stream in experts for s in stream for k in ("start","end") if start<float(s[k])<end})
        if mode==QE[0]:
            cuts=baseline_cuts
        else:
            grid=np.arange(start+CONTEXT["grid"],end,CONTEXT["grid"])
            cuts=np.array(sorted({round(float(x),4) for x in [*baseline_cuts,*expert_cuts,*grid] if start<x<end}|{float(start),float(end)}))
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
    for mode in (QE[1],):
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


def frozen_ra_audio(ng,idmt,workers,chordino,e,env,cache,engine_cache):
    import numpy as np
    a=ng.analyzer_instance()
    audio,sha=e["audio_path"],e["sha"]
    high=cache/"high-l3-v1"
    high.mkdir(parents=True,exist_ok=True)
    raw=ng.raw_features(ng.ARIA(ng.BASE),audio,cache/(sha+".npz"))
    duration=float(raw[2])
    if abs(duration-float(e["duration"]))>.05:
        raise ValueError("Audio duration mismatch: "+e["id"])
    c,b,energy,_=ng.l3_features(a,raw,{},audio,high,sha)[:4]
    times=np.arange(c.shape[1])*a.hop_length/a.sample_rate
    events,dc_raw,ch,hit=engine_evidence(workers,chordino,idmt,audio,duration,sha,env,engine_cache)
    roll=event_roll(events,times)
    pc,pb=ng.features_from_roll(roll,True)
    dc=ng.norm_columns(align_chroma(dc_raw,times))
    internal=frozen_predictions(ng,a,b,dc,pc,pb,energy,duration,ng.validate_segments(ch,duration))
    qc=rerank(ng,internal,dc,pc,pb,b,times,duration)
    temporal,_=temporal_predictions(ng,internal[CONTROL],dc,pc,pb,b,events,times,duration)
    experts=[internal[n] for n in (DC,BOTH,STABLE,BP[0],CH)]+[qc[QC_NEW[0]],temporal[QD03]]
    context,_=contextual_predictions(ng,temporal[QD02],experts,dc,pc,pb,b,events,times,duration)
    pred=context[PRIMARY]
    full=annotate_extensions(ng,pred,dc,roll,times)
    if len(full)!=len(pred) or any(ng.project_chord(x["chord"])!=y["chord"] or x["start"]!=y["start"] or x["end"]!=y["end"] for x,y in zip(full,pred)):
        raise ValueError("Extension projection changed frozen prediction")
    streams={n:internal[n] for n in (DC,BP[0],CH,CONTROL,STABLE)}
    streams[QD02]=temporal[QD02]
    streams["L5-12-A"]=classify(ng,a,c,b,energy,duration)
    return pred,full,streams,{"dc":dc,"pc":pc,"bass":b,"pb":pb,"times":times,
                              "events":events,"duration":duration},hit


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


def merge_segments(stream):
    out=[]
    for s in stream:
        if s["end"]<=s["start"]:
            continue
        if out and out[-1]["chord"]==s["chord"] and abs(out[-1]["end"]-s["start"])<=1e-5:
            out[-1]["end"]=s["end"]
        else:
            out.append(dict(s))
    return out


def root_of(label):
    if label in ("N","U","OTHER"):
        return label
    return label[:-1] if label.endswith("m") else label


def bin_duration(d):
    return "lt_0.30" if d<.30 else "0.30-0.60" if d<.60 else "0.60-1.20" if d<1.20 else "1.20-2.40" if d<2.40 else "ge_2.40"


def interval_labels(ng,ref,stream,duration):
    cuts=ng.m1_boundaries(duration,ref,stream)
    mids=[(a+z)/2 for a,z in zip(cuts,cuts[1:])]
    return zip(cuts,cuts[1:],ng.label_values(ref,mids,"U"),ng.label_values(stream,mids,"N"))


def overlap_labels(stream,a,z):
    counts=Counter()
    for s in stream:
        if s["start"]>=z: break
        w=min(z,s["end"])-max(a,s["start"])
        if w>0: counts[s["chord"]]+=w
    return counts


def acoustic_scores(ng,data):
    import numpy as np
    names=tuple(ng.M1_CHORDS)
    templates=np.zeros((len(names),12))
    for i,n in enumerate(names):
        r=ng.M1_NOTES.index(root_of(n))
        templates[i,(r+np.array([0,3 if n.endswith("m") else 4,7]))%12]=1/np.sqrt(3)
    def unit(x): return x/np.maximum(np.linalg.norm(x,axis=0,keepdims=True),1e-12)
    dc,pc=data["dc"],data["pc"]
    active=np.linalg.norm(pc,axis=0)>1e-12
    low=.75*data["bass"]+.25*data["pb"]
    low=low/np.maximum(low.sum(axis=0,keepdims=True),1e-12)
    bass=np.stack([low[ng.M1_NOTES.index(root_of(n))] for n in names])
    score=(1-.30*active)*(templates@unit(dc))+.30*active*(templates@unit(pc))+.10*bass
    t=data["times"]
    step=float(np.median(np.diff(t))) if len(t)>1 else max(data["duration"],.01)
    edges=np.r_[t,max(float(t[-1])+step,data["duration"])]
    prefix=np.column_stack((np.zeros(len(names)),np.cumsum(score*np.diff(edges),axis=1)))
    def ranked(a,z):
        values=np.array([np.interp(z,edges,x)-np.interp(a,edges,x) for x in prefix])
        if not np.any(values>1e-12): return []
        return [names[i] for i in np.argsort(-values,kind="stable")]
    return ranked


def oracle_diagnostics(ng,ref,pred,data,duration):
    names=set(ng.M1_CHORDS)
    ref=merge_segments(ref)
    pred=merge_segments(pred)
    ranked=acoustic_scores(ng,data)
    c=Counter({k:0. for k in ("label_oracle_fixed_segmentation_seconds","oracle_boundaries_qe_vote_seconds","oracle_boundaries_acoustic_seconds","oracle_boundaries_acoustic_top3_seconds")})
    c["eligible_seconds"]=sum(z-a for a,z,r,p in interval_labels(ng,ref,pred,duration) if r in names)
    c["baseline_correct_seconds"]=sum(z-a for a,z,r,p in interval_labels(ng,ref,pred,duration) if r in names and r==p)
    fixed=[]
    for s in pred:
        a,z=max(0.,s["start"]),min(duration,s["end"])
        if z<=a: continue
        overlaps=overlap_labels(ref,a,z)
        c["label_oracle_fixed_segmentation_seconds"]+=max((v for k,v in overlaps.items() if k in names),default=0.)
        candidates=ranked(a,z)
        fixed.append({**s,"chord":candidates[0] if candidates else "N"})
    c["acoustic_fixed_segmentation_seconds"]=sum(z-a for a,z,r,p in interval_labels(ng,ref,fixed,duration) if r in names and r==p)
    for s in ref:
        chord=s["chord"]
        if chord not in names: continue
        a,z=max(0.,s["start"]),min(duration,s["end"])
        if z<=a: continue
        w=z-a
        overlaps=overlap_labels(pred,a,z)
        best=max(overlaps,key=overlaps.get) if overlaps else "N"
        candidates=ranked(a,z)
        c["oracle_boundaries_qe_vote_seconds"]+=w*(best==chord)
        c["oracle_boundaries_acoustic_seconds"]+=w*(bool(candidates) and candidates[0]==chord)
        c["oracle_boundaries_acoustic_top3_seconds"]+=w*(chord in candidates[:3])
        # Ref segments grouped by duration; errors weighted by segment seconds.
        k="duration:"+bin_duration(w)+":"
        correct=overlaps.get(chord,0.)
        c[k+"segments"]+=1; c[k+"seconds"]+=w
        c[k+"correct_seconds"]+=correct
        c[k+"mostly_missed"]+=correct<.5*w
        c[k+"completely_missed"]+=correct<=1e-5
    return dict(c)


def evidence_at(data,t):
    import numpy as np
    times=data["times"]
    left=(times>=t-.20)&(times<t)
    right=(times>=t)&(times<t+.20)
    if not left.any() or not right.any(): return {}
    out={}
    def averages(x):
        a,b=x[:,left].mean(axis=1),x[:,right].mean(axis=1)
        if np.linalg.norm(a)<1e-12 or np.linalg.norm(b)<1e-12: return None
        return a,b
    for key in ("dc","pc","bass","pb"):
        pair=averages(data[key])
        if pair is not None:
            a,b=pair
            out[key+"_cosine_change"]=float(np.clip(1-np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)),0,2))
    pair=averages(data["dc"])
    if pair is not None:
        # Harte-inspired tonal centroid change, exploratory feature at fixed windows.
        k=np.arange(12)
        phi=np.vstack([np.sin(7*np.pi*k/6),np.cos(7*np.pi*k/6),
                       np.sin(3*np.pi*k/2),np.cos(3*np.pi*k/2),
                       .5*np.sin(2*np.pi*k/3),.5*np.cos(2*np.pi*k/3)])
        a,b=pair
        out["dc_tonal_change"]=float(np.linalg.norm(phi@(b/b.sum()-a/a.sum())))
    events=data["events"]
    out["bp_onsets_150ms"]=sum(abs(float(e[0])-t)<=.075 and e[3]>=.3 and e[1]-e[0]>=.08 for e in events)
    return out


def transition_diagnostics(er,ref,pred,experts,data,counts):
    c=Counter()
    tol,eps=er.TRANSITION_TOLERANCE,er.EPSILON
    left,right=eligible_events(er,ref,ref),eligible_events(er,ref,pred)
    temporal=match_pairs(left,right,tol,eps)
    harmonic=match_pairs(left,right,tol,eps,True)
    official=(counts["transition_expected"],counts["transition_predicted"],counts["transition_matched"],counts["temporal_matched"])
    if (len(left),len(right),len(harmonic),len(temporal))!=official:
        raise ValueError("Diagnostic transition mask/match differs from official evaluator")
    c.update(expected=len(left),detected=len(right),matched_harmonic=len(harmonic),matched_temporal=len(temporal))
    for threshold in (.05,.10,.25,.50):
        # Same official eligible events, only matching distance changes.
        k="sweep:"+str(threshold)+":"
        c[k+"temporal"]=len(match_pairs(left,right,threshold,eps))
        c[k+"harmonic"]=len(match_pairs(left,right,threshold,eps,True))
    time_left={i for i,j in temporal}; time_right={j for i,j in temporal}
    harm_left={i for i,j in harmonic}
    for i,j in temporal:
        a,b=left[i],right[j]
        drift=b["time"]-a["time"]
        c["timing_abs_seconds"]+=abs(drift)
        c["timing_signed_seconds"]+=drift
        c["timing_early"]+=drift<-.05
        c["timing_late"]+=drift>.05
        c["timing_within_50ms"]+=abs(drift)<=.05
        before=a["from"]==b["from"]; after=a["to"]==b["to"]
        c["pair:"+("both_correct" if before and after else "before_wrong" if not before and after else "after_wrong" if before and not after else "both_wrong")]+=1
        if not (before and after):
            if "N" in (a["from"],a["to"],b["from"],b["to"]):
                c["pair_error:involves_N"]+=1
            elif root_of(a["from"])==root_of(b["from"]) and root_of(a["to"])==root_of(b["to"]):
                c["pair_error:quality_only"]+=1
            else:
                c["pair_error:root_involved"]+=1
    def feature(category,t):
        c["feature:"+category+":events"]+=1
        for k,v in evidence_at(data,t).items():
            c["feature:"+category+":"+k+":n"]+=1
            c["feature:"+category+":"+k+":sum"]+=v
    for i,e in enumerate(left):
        feature("reference_matched_time" if i in time_left else "reference_missed_time",e["time"])
    for j,e in enumerate(right):
        if j not in time_right: feature("predicted_extra_time",e["time"])
    # Exact and time-only support from each expert, using one-to-one matching.
    # Union is an optimistic coverage diagnostic, not a realizable selector.
    union_h=set(); union_t=set()
    for name,p in experts.items():
        events=eligible_events(er,ref,p)
        h={i for i,j in match_pairs(left,events,tol,eps,True)}
        t={i for i,j in match_pairs(left,events,tol,eps)}
        union_h|=h; union_t|=t
        c["expert:"+name+":harmonic_found"]+=len(h)
        c["expert:"+name+":temporal_found"]+=len(t)
        c["expert:"+name+":harmonic_misses_recoverable"]+=len(h-harm_left)
        c["expert:"+name+":temporal_misses_recoverable"]+=len(t-time_left)
    c["union_harmonic_misses_recoverable"]=len(union_h-harm_left)
    c["union_temporal_misses_recoverable"]=len(union_t-time_left)
    c["missed_temporal"]=len(left)-len(temporal)
    c["extra_temporal"]=len(right)-len(temporal)
    c["missed_harmonic"]=len(left)-len(harmonic)
    c["extra_harmonic"]=len(right)-len(harmonic)
    return dict(c)


def summarize(dataset,ng,idmt,rows):
    counts=sum_counts(r["counts"] for r in rows)
    d=sum_counts(r["transitions"] for r in rows)
    o=sum_counts(r["oracle"] for r in rows)
    total=d["expected"]+d["detected"]
    duration={}
    for k in ("lt_0.30","0.30-0.60","0.60-1.20","1.20-2.40","ge_2.40"):
        p="duration:"+k+":"
        duration[k]={x:o.get(p+x,0) for x in ("segments","seconds","correct_seconds","mostly_missed","completely_missed")}
        duration[k]["accuracy"]=pct(duration[k]["correct_seconds"],duration[k]["seconds"])
    features={}
    for key,v in d.items():
        if key.startswith("feature:") and key.endswith(":sum"):
            _,category,feature,_=key.split(":")
            n=d[key[:-3]+"n"]
            features.setdefault(category,{})[feature]={"mean":v/n if n else None,"observations":n}
    experts={}
    for key,v in d.items():
        if key.startswith("expert:"):
            _,name,metric=key.split(":")
            experts.setdefault(name,{})[metric]=v
    n=o["eligible_seconds"]
    oracle={k:pct(v,n) for k,v in o.items() if k.endswith("_seconds") and not k.startswith("duration:") and k!="eligible_seconds"}
    events={k:d[k] for k in ("expected","detected","matched_harmonic","matched_temporal","missed_temporal","extra_temporal","missed_harmonic","extra_harmonic")}
    events.update(harmonic_precision=pct(d["matched_harmonic"],d["detected"]),
                  harmonic_recall=pct(d["matched_harmonic"],d["expected"]),
                  mean_abs_timing_ms=1000*d.get("timing_abs_seconds",0)/d["matched_temporal"] if d["matched_temporal"] else None,
                  mean_signed_timing_ms=1000*d.get("timing_signed_seconds",0)/d["matched_temporal"] if d["matched_temporal"] else None,
                  early=d.get("timing_early",0),late=d.get("timing_late",0),within_50ms=d.get("timing_within_50ms",0))
    return {"recordings":len(rows),"metrics":control_metrics(dataset,ng,idmt,counts),
            "counts":counts,"RA01":{"events":events,
                 "fixed_event_mask_tolerance_sweep":{str(t):{k+"_f1":pct(2*d["sweep:"+str(t)+":"+k],total) for k in ("temporal","harmonic")} for t in (.05,.10,.25,.50)},
                 "temporal_pair_labels":{k[5:]:v for k,v in d.items() if k.startswith("pair:")},
                 "temporal_pair_error_types":{k[11:]:v for k,v in d.items() if k.startswith("pair_error:")},
                 "fixed_event_label_upper_bound_f1":pct(2*d["matched_temporal"],total)},
            "RA02":{"eligible_seconds":n,"accuracy_percent":oracle,
                    "acoustic_same_scorer_boundary_gain_pp":(oracle["oracle_boundaries_acoustic_seconds"]-oracle["acoustic_fixed_segmentation_seconds"]) if n else None},
            "RA03":{"reference_segment_duration_bins_seconds":duration},
            "RA04":{"experts":experts,"union_harmonic_misses_recoverable":d["union_harmonic_misses_recoverable"],
                    "union_temporal_misses_recoverable":d["union_temporal_misses_recoverable"],
                    "window_evidence":features}}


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
        entries=[entries[0],entries[12]] if dataset=="idmt" else entries[:1]
    inputs=[]
    for e in entries:
        sha=digest(e["audio_path"])
        if dataset!="idmt" and sha!=e["sha256"]:
            raise ValueError("Audio hash mismatch: "+e["id"])
        e["sha"]=sha
        inputs.append([e["id"],sha,digest(e["ref_path"]),digest(e["jams_path"]) if dataset=="guitarset" else None])
    return entries,root,inputs


def run_ra(args,ng,idmt,er,workers,chordino,env,dataset):
    entries,root,inputs=load_ra_entries(args,ng,idmt,dataset)
    seal={"version":VERSION,"dataset":dataset,"smoke":args.smoke,"environment":env,"inputs_sha":signature(inputs)}
    sig=signature(seal)
    folder=root/sig/("smoke" if args.smoke else "full")/"R-A"
    cp=folder/"checkpoints"
    cp.mkdir(parents=True,exist_ok=True)
    cache_sig=hashlib.sha256(("raw-cqt-v1"+env["aria.py"]+inspect.getsource(ng.raw_features)+"".join(env["core_versions"])).encode()).hexdigest()[:16]
    cache=ng.DATASET_DIR/"ablation"/"raw_features"/cache_sig if dataset=="guitarset" else folder/"temporary_features"
    engine_cache=None if args.no_engine_cache else root/"ra_engine_cache"
    if dataset=="guitarset": print("Feature cache:",cache)
    print(f"{VERSION} | {dataset} | {len(entries)} recordings | frozen {PRIMARY}")
    print("Reports:",folder,flush=True)
    rows=[]
    start=time.monotonic()
    hits=0
    for i,e in enumerate(entries,1):
        path=cp/(signature(e["id"])+".json")
        if path.exists():
            row=json.loads(path.read_text(encoding="utf-8"))
            if row.get("signature")!=sig or row["id"]!=e["id"]:
                raise ValueError("Checkpoint mismatch")
            status="resumed"
        else:
            try:
                if digest(e["audio_path"])!=e["sha"] or digest(e["ref_path"])!=inputs[i-1][2]:
                    raise ValueError("Input changed during run: "+e["id"])
                pred,full,experts,data,hit=frozen_ra_audio(ng,idmt,workers,chordino,e,env,cache,engine_cache)
                hits+=int(hit)
                counts,ref,official_pred,duration=frozen_counts(dataset,ng,idmt,er,e,pred,full,data["duration"])
                transitions=transition_diagnostics(er,ref,official_pred,experts,data,counts)
                oracle=oracle_diagnostics(ng,ref,official_pred,data,duration)
                if abs(oracle["eligible_seconds"]-counts["harmonic"])>.05 or abs(oracle["baseline_correct_seconds"]-counts["chord_correct"])>.05:
                    raise ValueError("Diagnostic family eligibility disagrees with official metric: "+e["id"])
                row={"signature":sig,"id":e["id"],"group":e["group"],"style":e["style_group"],
                     "capture":e.get("capture",""),"counts":counts,"transitions":transitions,"oracle":oracle}
                write_json(path,row)
                status="cached engines" if hit else "evaluated"
            finally:
                if dataset!="guitarset" and cache.exists():
                    shutil.rmtree(cache)
        rows.append(row)
        print(f"[{i}/{len(entries)}] {e['id']} | {status}",flush=True)
    overall=summarize(dataset,ng,idmt,rows)
    groups={}
    # Full diagnostic summaries by split; concise style/capture statistics avoid large reports.
    for group in sorted({r["group"] for r in rows}):
        groups[group]=summarize(dataset,ng,idmt,[r for r in rows if r["group"]==group])
    detail={}
    for field in ("style","capture"):
        detail[field]={}
        for value in sorted({r[field] for r in rows if r[field]}):
            s=summarize(dataset,ng,idmt,[r for r in rows if r[field]==value])
            detail[field][value]={"recordings":s["recordings"],"metrics":s["metrics"],"events":s["RA01"]["events"],
                                  "RA02":s["RA02"],"RA03":s["RA03"]}
    reproduction={}
    if not args.smoke:
        for g,h in HISTORY[dataset].items():
            s=overall if g=="all" else groups[g]
            reproduction[g]={"metrics":{k:abs(s["metrics"][k]-v)<.01 if s["metrics"][k] is not None else False for k,v in h["metrics"].items()},
                             "events":{k:s["RA01"]["events"][k]==v for k,v in h["events"].items()}}
    verified=bool(reproduction) and all(all(x.values()) for v in reproduction.values() for x in v.values())
    protocol={
        "RA01":"Official 250 ms one-to-one matching unchanged. Tolerance sweep holds the official eligibility mask fixed. Label-attribution uses same temporally matched pairs; independently matched harmonic set can differ.",
        "RA02":"Annotation-assisted diagnostic only. Fixed-segmentation label oracle uses true labels to bound duration accuracy. Oracle boundaries supply times, not chord labels, to majority vote and a fixed acoustic triad scorer. Acoustic scorer selects one of 24 major/minor labels (or N if no evidence) on both segmentations; neither is the frozen QE decoder. No oracle is a deployable result.",
        "RA03":"Contiguous equal projected family segments are merged; supported major/minor only. Mostly missed = less than half duration correctly labeled; completely missed = at most 10 microseconds correct.",
        "RA04":"One-to-one per-expert matching, union is an optimistic diagnostic, not performance. Windowed cosine and tonal-centroid novelty are measured around official reference events and excess predicted events; no causal interpretation or thresholds fitted. Basic Pitch onset counts are not proof of strums.",
        "independence":"All datasets previously evaluated; training overlap possible. No new independent validation or training.",
        "metrics":"Same frozen evaluators, labels and denominators. Exact accuracy ignores inversions. No music or per-event predictions are written to reports.",
        "cache":"Optional reusable local compressed engine evidence, keyed by audio and engine signatures, not reference labels. Not a report; exclude from Git."
    }
    report={"version":VERSION,"signature":sig,"dataset":dataset,"smoke":args.smoke,"primary":PRIMARY,
            "environment":env,"input_signature":seal["inputs_sha"],"overall":overall,"groups":groups,"breakdowns":detail,
            "control_reproduction":reproduction,"control_verified":verified,"protocol":protocol,
            "elapsed_seconds":round(time.monotonic()-start,2),"engine_cache_hits_this_run":hits}
    write_json(folder/"ablation.json",report)
    # One compact row per recording: aggregate metrics only, not event lists or frame arrays.
    fields=["id","group","style","capture",*METRICS,"exact_chord_accuracy","expected","detected",
            "matched_harmonic","matched_temporal","missed_temporal","extra_temporal",
            "oracle_boundary_acoustic_accuracy","acoustic_fixed_accuracy","label_oracle_fixed_accuracy",
            "expert_union_harmonic_recoverable"]
    with (folder/"per_recording.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        for r in rows:
            ev=r["transitions"]; o=r["oracle"]; n=o["eligible_seconds"]
            w.writerow({**{k:r[k] for k in ("id","group","style","capture")},
                        **control_metrics(dataset,ng,idmt,r["counts"]),
                        **{k:ev[k] for k in ("expected","detected","matched_harmonic","matched_temporal","missed_temporal","extra_temporal")},
                        "oracle_boundary_acoustic_accuracy":pct(o["oracle_boundaries_acoustic_seconds"],n),
                        "acoustic_fixed_accuracy":pct(o["acoustic_fixed_segmentation_seconds"],n),
                        "label_oracle_fixed_accuracy":pct(o["label_oracle_fixed_segmentation_seconds"],n),
                        "expert_union_harmonic_recoverable":ev["union_harmonic_misses_recoverable"]})
    def show(v): return "N/A" if v is None else f"{v:.4f}"
    for g,s in [*groups.items(),("all",overall)] if len(groups)>1 else [("all",overall)]:
        print("\n"+dataset+" | "+g+" | "+str(s["recordings"])+" recordings")
        print(PRIMARY," | ".join(k+": "+show(v) for k,v in s["metrics"].items()))
        print("RA01 events:",json.dumps(s["RA01"]["events"],separators=(",",":")))
        print("RA01 pair labels:",json.dumps(s["RA01"]["temporal_pair_labels"],separators=(",",":")))
        print("RA02 oracle (DIAGNOSTIC ONLY):"," | ".join(k+": "+show(v) for k,v in s["RA02"]["accuracy_percent"].items()))
        print("RA03 duration:"," | ".join(k+": "+show(v["accuracy"])+"% ("+str(v["mostly_missed"])+"/"+str(v["segments"])+" mostly missed)" for k,v in s["RA03"]["reference_segment_duration_bins_seconds"].items()))
        print("RA04 union expert misses recoverable: harmonic",s["RA04"]["union_harmonic_misses_recoverable"],
               "| temporal",s["RA04"]["union_temporal_misses_recoverable"])
    print("Control reproduction:",json.dumps(reproduction,separators=(",",":")) if reproduction else "smoke only; not aggregate verification")
    print("Elapsed seconds:",report["elapsed_seconds"])
    print("Report bytes:",(folder/"ablation.json").stat().st_size)
    print("Reports:",folder,flush=True)
    if not args.smoke and not verified:
        raise RuntimeError("Frozen QE-02 reproduction failed; do not interpret diagnostics. Checkpoints retained.")
    if not args.keep_checkpoints:
        shutil.rmtree(cp)


def main():
    parser=argparse.ArgumentParser(description="R-A: frozen QE-02 harmonic transition diagnosis")
    parser.add_argument("--worker",choices=ENGINES,help=argparse.SUPPRESS)
    mode=parser.add_mutually_exclusive_group()
    for flag in ("full","smoke","doctor"):
        mode.add_argument("--"+flag,action="store_true")
    parser.add_argument("--dataset",choices=("both","guitarset","idmt","rwc","all"),default="both")
    parser.add_argument("--allow-missing",action="store_true")
    parser.add_argument("--confirm-rwc-alignment",action="store_true")
    parser.add_argument("--keep-checkpoints",action="store_true")
    parser.add_argument("--no-engine-cache",action="store_true")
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
    if not args.doctor and "idmt" in datasets and not args.allow_missing:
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
            print(json.dumps(env,indent=2)); print("R-A preflight OK"); return
        for dataset in datasets:
            run_ra(args,ng,idmt,er,workers,chordino,env,dataset)
    finally:
        for w in workers.values(): w.close()


if __name__=="__main__":
    main()
