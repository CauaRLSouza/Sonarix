import argparse
import csv
import hashlib
import inspect
import json
import shutil
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

VERSION = "6.0-PA"
NOTES = tuple("C C# D D# E F F# G G# A A# B".split())
CHORDS = tuple(n+s for n in NOTES for s in ("","m"))
STAGES = ("acoustic", "tonal", "contextual", "decoded", "final")
RANK_STAGES = ("acoustic","tonal","contextual","frame_contextual")
BASE = Path(__file__).resolve().parent
EPS = 1e-8

def atomic(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data,ensure_ascii=False,separators=(",",":"),allow_nan=False),encoding="utf-8")
    temp.replace(path)

def ratio(a,b):
    return 100*a/b if b>EPS else None

def root_index(label):
    if label in CHORDS:
        return CHORDS.index(label)//2
    return -1

def sample_labels(stream, mid, default="U"):
    out=[]
    i=0
    for t in mid:
        while i<len(stream) and stream[i]["end"]<=t:
            i+=1
        out.append(stream[i]["chord"] if i<len(stream) and stream[i]["start"]<=t<stream[i]["end"] else default)
    return np.asarray(out)

def stage_label(states):
    return np.asarray(CHORDS+("N",))[np.asarray(states,dtype=int)]

def diagnostic(expert, final, expected, roots, roll):
    a=expert["analyzer"]
    chroma,bass,_,duration=expert["data"][:4]
    duration=float(duration)
    fps=a.sample_rate/a.hop_length
    boundaries=np.asarray(expert["boundaries"],dtype=int)
    frames=chroma.shape[1]
    if roll.shape!=(128,frames):
        raise ValueError("Annotation roll shape mismatch")
    cuts=np.unique(np.clip(np.r_[0.,duration,np.arange(frames+1)/fps,
             boundaries/fps,*[s[k] for stream in (final,expected,roots) for s in stream for k in ("start","end")]],0,duration))
    w=np.diff(cuts)
    mid=(cuts[:-1]+cuts[1:])/2
    positive=w>EPS
    w,mid=w[positive],mid[positive]
    frame=np.clip(np.floor(mid*fps).astype(int),0,frames-1)
    seg=np.clip(np.searchsorted(boundaries/fps,mid,side="right")-1,0,len(boundaries)-2)
    ref=sample_labels(expected,mid)
    root_ref=sample_labels(roots,mid)
    truth=np.asarray([NOTES.index(n) if n in NOTES else -1 for n in root_ref])
    final_label=sample_labels(final,mid,"OTHER")
    valid=truth>=0
    family=np.isin(ref,CHORDS)
    states={k:np.argmax(expert[v],axis=1)[seg] for k,v in
            (("acoustic","scores"),("tonal","emissions"),("contextual","contextual"))}
    states["decoded"]=expert["sequence"][seg]
    labels={k:stage_label(v) for k,v in states.items()}
    labels["final"]=final_label
    root_pred={k:np.asarray([root_index(x) for x in v]) for k,v in labels.items()}
    ok={k:valid & (v==truth) for k,v in root_pred.items()}
    c_ok={k:family & (v==ref) for k,v in labels.items()}
    wrong=valid & ~ok["final"]
    nc=(ref=="N")
    z=expert["silence"][seg]
    c=Counter()
    def add(key,mask):
        c[key]=float(w[mask].sum())
    add("root_seconds",valid)
    add("family_seconds",family)
    add("final_root_wrong_seconds",wrong)
    add("family_root_seconds",family)
    add("family_final_root_correct_seconds",family & (root_pred["final"]==np.asarray([root_index(x) for x in ref])))
    add("nc_seconds",nc)
    add("nc_correct_seconds",nc & (final_label=="N"))
    for k in STAGES:
        add(k+"_root_correct_seconds",ok[k])
        add(k+"_family_correct_seconds",c_ok[k])
    for p,q in zip(STAGES,STAGES[1:]):
        add(p+"_to_"+q+"_root_recovered",valid & ~ok[p] & ok[q])
        add(p+"_to_"+q+"_root_regressed",ok[p] & ~ok[q])
        add(p+"_to_"+q+"_chord_recovered",family & ~c_ok[p] & c_ok[q])
        add(p+"_to_"+q+"_chord_regressed",c_ok[p] & ~c_ok[q])
    ranks={}
    for k,matrix,idx in (("acoustic",expert["scores"],seg),("tonal",expert["emissions"],seg),
                         ("contextual",expert["contextual"],seg),("frame_contextual",expert["frame_emissions"],frame)):
        r=np.asarray(matrix[:,:24]).reshape(-1,12,2).max(axis=2)[idx]
        score=r[np.arange(len(mid)),np.maximum(truth,0)]
        rank=1+np.sum(r>score[:,None]+1e-10,axis=1)
        tied=np.sum(np.abs(r-score[:,None])<=1e-10,axis=1)>1
        available=valid & (~z if k!="frame_contextual" else np.ptp(r,axis=1)>1e-10)
        ranks[k]=rank
        for cohort,mask in (("all",valid),("final_wrong",wrong)):
            add(k+"_"+cohort+"_rank_eligible_seconds",mask & available)
            add(k+"_"+cohort+"_tied_seconds",mask & available & tied)
            for n in (1,2,3,5):
                add(k+"_"+cohort+f"_top{n}_seconds",mask & available & (rank<=n))
    remain=wrong.copy()
    for name,k in (("boundary_refinement","decoded"),("sequence_decode","contextual"),
                   ("local_neighbor_context","tonal"),("key_prior","acoustic")):
        hit=remain & ok[k]
        add("bucket_"+name,hit)
        remain &= ~hit
    for name,mask in (("acoustic_silence_gate",z),("acoustic_top3_not_selected",ranks["acoustic"]<=3),
                      ("acoustic_outside_top3",np.ones(len(mid),dtype=bool))):
        hit=remain & mask
        add("bucket_"+name,hit)
        remain &= ~hit
    add("final_wrong_predicted_N_seconds",wrong & (final_label=="N"))
    add("rooted_silence_gate_seconds",valid & z)
    true_active=roll[:,frame]>0
    note_active=true_active.any(axis=0)
    low=np.argmax(true_active,axis=0)%12
    present=np.zeros(len(mid),dtype=bool)
    for pc in range(12):
        present |= (truth==pc) & true_active[pc::12].any(axis=0)
    bp=bass[:,frame]
    cp=chroma[:,frame]
    low_est=np.argmax(bp,axis=0)
    low_nonzero=bp.max(axis=0)>EPS
    chroma_nonzero=cp.max(axis=0)>EPS
    chroma_rank=1+np.sum(cp.T>cp[np.maximum(truth,0),np.arange(len(mid))][:,None]+1e-10,axis=1)
    for cohort,mask in (("all",valid),("final_wrong",wrong),("final_correct",ok["final"])):
        add(cohort+"_seconds",mask)
        add(cohort+"_notes_present_seconds",mask & note_active)
        add(cohort+"_root_note_present_seconds",mask & present)
        add(cohort+"_lowest_is_root_seconds",mask & note_active & (low==truth))
        add(cohort+"_bass_matches_lowest_seconds",mask & note_active & low_nonzero & (low_est==low))
        add(cohort+"_chroma_top3_seconds",mask & chroma_nonzero & (chroma_rank<=3))
    confusion=Counter()
    for r,p,t in zip(truth[wrong],root_pred["final"][wrong],w[wrong]):
        confusion[NOTES[r]+"->"+(NOTES[p] if p>=0 else "N/OTHER")]+=float(t)
    intervals=Counter()
    for r,p,t in zip(truth[wrong],root_pred["final"][wrong],w[wrong]):
        intervals[str((int(p)-int(r))%12) if p>=0 else "N/OTHER"]+=float(t)
    if abs(sum(v for k,v in c.items() if k.startswith("bucket_"))-c["final_root_wrong_seconds"])>.001:
        raise ValueError("Diagnostic bucket accounting mismatch")
    return dict(c),dict(confusion),dict(intervals)

def merge(rows,key):
    c=Counter()
    for r in rows:
        c.update(r[key])
    return dict(c)

def summary(rows,ng):
    c=merge(rows,"diagnostics")
    control=ng.harmony_metrics(merge(rows,"control"))
    stages={k:{"root_accuracy_all":ratio(c[k+"_root_correct_seconds"],c["root_seconds"]),
               "chord_accuracy":ratio(c[k+"_family_correct_seconds"],c["family_seconds"])} for k in STAGES}
    rank={}
    for k in RANK_STAGES:
        rank[k]={}
        for cohort,den in (("all",c["root_seconds"]),("final_wrong",c["final_root_wrong_seconds"])):
            prefix=k+"_"+cohort
            rank[k][cohort]={"coverage":ratio(c[prefix+"_rank_eligible_seconds"],den),
                             "ties":ratio(c[prefix+"_tied_seconds"],den),
                             **{f"top{n}":ratio(c[prefix+f"_top{n}_seconds"],den) for n in (1,2,3,5)}}
    buckets={k[7:]:{"seconds":v,"percent_of_root_errors":ratio(v,c["final_root_wrong_seconds"])}
             for k,v in c.items() if k.startswith("bucket_")}
    notes={}
    for cohort in ("all","final_wrong","final_correct"):
        den=c[cohort+"_seconds"]
        active=c[cohort+"_notes_present_seconds"]
        notes[cohort]={"notes_coverage":ratio(active,den),
            "reference_root_present":ratio(c[cohort+"_root_note_present_seconds"],active),
            "reference_lowest_is_root":ratio(c[cohort+"_lowest_is_root_seconds"],active),
            "estimated_bass_matches_annotated_lowest":ratio(c[cohort+"_bass_matches_lowest_seconds"],active),
            "root_in_chroma_top3":ratio(c[cohort+"_chroma_top3_seconds"],den)}
    mistakes=merge(rows,"confusion")
    return {"recordings":len(rows),"control":control,"stages":stages,"rank":rank,"error_buckets":buckets,
            "note_evidence":notes,"root_error_intervals":merge(rows,"intervals"),
            "top_root_confusions":dict(sorted(mistakes.items(),key=lambda p:-p[1])[:15]),
            "counts":c}

def main():
    import aria_ablation as ng
    import scipy,soundfile
    from evaluate_guitarset import get_reference_path
    p=argparse.ArgumentParser()
    p.add_argument("--full",action="store_true",required=True)
    p.add_argument("--keep-checkpoints",action="store_true")
    args=p.parse_args()
    if ng.VERSION!="5.3-NG" or ng.CONTROL!="L5-12-A":
        p.error("P-A needs the existing 5.3-NG aria_ablation.py")
    entries=ng.m1_entries(ng.load_json(ng.MANIFEST_PATH))
    paths=defaultdict(list)
    for f in ng.DATASET_DIR.rglob("*.jams"):
        paths[f.stem].append(f)
    env={k:ng.hash_file(BASE/k) for k in ("aria.py","aria_ablation.py","evaluate_aria_real.py","evaluate_guitarset.py","aria_diagnostic_pa.py")}
    env["manifest"]=ng.hash_file(ng.MANIFEST_PATH)
    env["versions"]=[ng.librosa.__version__,np.__version__,scipy.__version__,soundfile.__version__]
    env["control_config"]=ng.CONFIGS[ng.CONTROL]
    hashes={}
    for e in entries:
        ident=e["id"]
        if len(paths[ident])!=1:
            raise ValueError(f"Expected one JAMS for {ident}, found {len(paths[ident])}")
        audio=ng.DATASET_DIR/e["audio"]
        if ng.hash_file(audio)!=e["sha256"]:
            raise ValueError("Audio hash mismatch: "+ident)
        hashes[ident]=[e["sha256"],ng.hash_file(paths[ident][0]),ng.hash_file(get_reference_path(e,"performed"))]
    signature=hashlib.sha256(json.dumps([VERSION,env,hashes],sort_keys=True).encode()).hexdigest()[:16]
    out=ng.DATASET_DIR/"ablation"/signature/"full"/"P-A"
    cps=out/"checkpoints"
    cps.mkdir(parents=True,exist_ok=True)
    cache_sig=hashlib.sha256(("raw-cqt-v1"+env["aria.py"]+inspect.getsource(ng.raw_features)+ng.librosa.__version__+np.__version__+scipy.__version__+soundfile.__version__).encode()).hexdigest()[:16]
    cache=ng.DATASET_DIR/"ablation"/"raw_features"/cache_sig
    high_cache=cache/"high-l3-v1"
    print(f"{VERSION} | 1 frozen configuration | {len(entries)} recordings",flush=True)
    print("Feature cache (read if present):",cache,flush=True)
    print("Reports:",out,flush=True)
    started=time.perf_counter()
    rows=[]
    for i,e in enumerate(entries,1):
        ident=e["id"]
        cp=cps/(ident+".json")
        if cp.exists():
            row=ng.load_json(cp)
            if row.get("signature")!=signature:
                raise ValueError("Checkpoint signature mismatch")
            rows.append(row)
            print(f"[{i}/{len(entries)}] {ident} | resumed",flush=True)
            continue
        a=ng.analyzer_instance()
        audio=ng.DATASET_DIR/e["audio"]
        sha=e["sha256"]
        tag=hashlib.sha256(json.dumps({"algorithm":"gaussian-nnls-v1","resolution":a.resolution,
             "tuned":getattr(a,"tuned",False),"whiten":getattr(a,"nnls_whiten",False),
             "decay":getattr(a,"nnls_decay",1.),"scipy":scipy.__version__,"numpy":np.__version__,
             "librosa":ng.librosa.__version__},sort_keys=True).encode()).hexdigest()[:16]
        with tempfile.TemporaryDirectory(prefix="aria_pa_") as td:
            tmp=Path(td)
            raw_path=cache/(sha+".npz")
            raw=ng.raw_features(ng.ARIA(ng.BASE),audio,raw_path if raw_path.exists() else tmp/"raw.npz")
            high_path=high_cache/"nnls"/f"{sha}-{tag}.npz"
            data=ng.l3_features(a,raw,{},audio,high_cache if high_path.exists() else tmp,sha)[:4]
            expert=ng.m2_prepare_expert(a,data)
            final=ng.m2_control(expert)
            duration=float(raw[2])
            if abs(duration-float(e["duration"]))>.05:
                raise ValueError("Duration mismatch: "+ident)
            reference,expected=ng.load_guitarset_reference(e,"performed")
            roots=sorted([{"start":float(s["start"]),"end":float(s["end"]),
                         "chord":ng.original_root(s["original_chord"])} for s in reference["original_segments"]],key=lambda s:s["start"])
            roll,_=ng.note_roll(paths[ident][0],data[0].shape[1],a.sample_rate/a.hop_length)
            diag,conf,intervals=diagnostic(expert,final,expected,roots,roll)
            control,_=ng.compact_eval(e,final,duration)
            for x,y in (("root_seconds","extended_duration"),("final_root_correct_seconds","extended_correct"),
                        ("family_seconds","harmonic"),("final_family_correct_seconds","chord_correct")):
                if abs(diag[x]-control[y])>.05:
                    raise ValueError(f"Diagnostic vs official evaluator mismatch: {ident}: {x} {diag[x]} vs {control[y]}")
        row=dict(signature=signature,id=ident,player=e["player"],style=e["style"],
                 diagnostics=diag,control=control,confusion=conf,intervals=intervals)
        atomic(cp,row)
        rows.append(row)
        print(f"[{i}/{len(entries)}] {ident}",flush=True)
    groups={}
    for part,players in ng.PARTITIONS.items():
        selected=[r for r in rows if r["player"] in players]
        result=summary(selected,ng)
        history=ng.BASE_HISTORY[part]
        result["control_reproduction_ok"]=all(abs(result["control"][k]-v)<.01 for k,v in zip(ng.L6B_METRICS,history))
        result["by_genre"]={s:summary([r for r in selected if r["style"]==s],ng) for s in sorted({r["style"] for r in selected})}
        groups[part]=result
    report=dict(version=VERSION,signature=signature,environment=env,configurations=[ng.CONTROL],
                protocol={"references":"diagnostic only, never input to classifier",
                          "rank":"optimistic ties; denominator includes all root-eligible time in cohort; segment silence masked",
                          "buckets":"last observed correct-to-wrong stage, not causal proof",
                          "frame_rank":"frame contextual emissions; not an independent decoder",
                          "former_holdout":"already inspected; not independent",
                          "idmt":"not used in this experiment"},
                groups=groups,elapsed_seconds=round(time.perf_counter()-started,2))
    ng.save_json(out/"ablation.json",report)
    with (out/"per_recording.csv").open("w",newline="",encoding="utf-8-sig") as f:
        keys=["id","player","style"]+sorted({k for r in rows for k in r["diagnostics"]})
        writer=csv.DictWriter(f,fieldnames=keys)
        writer.writeheader()
        for r in rows:
            writer.writerow({**{k:r[k] for k in ("id","player","style")},**r["diagnostics"]})
    for part,res in groups.items():
        print("\n"+part)
        print("Control reproduction:",res["control_reproduction_ok"])
        print("Control:",json.dumps(res["control"]))
        print("Stage accuracy:",json.dumps(res["stages"]))
        print("Root ranks on final errors:",json.dumps({k:v["final_wrong"] for k,v in res["rank"].items()}))
        print("Root error buckets:",json.dumps(res["error_buckets"]))
        print("Note evidence on errors:",json.dumps(res["note_evidence"]["final_wrong"]))
        print("Root confusion intervals:",json.dumps(res["root_error_intervals"]))
    verified=all(r["control_reproduction_ok"] for r in groups.values())
    if verified and not args.keep_checkpoints:
        shutil.rmtree(cps)
    print("Control reproduction:",verified)
    print("Elapsed seconds:",report["elapsed_seconds"])
    print("Report bytes:",(out/"ablation.json").stat().st_size)
    print("Reports:",out)

if __name__=="__main__":
    main()
