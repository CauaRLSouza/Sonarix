import argparse
import csv
import hashlib
import json
import statistics
from collections import defaultdict, Counter
from pathlib import Path

BASE = Path(__file__).resolve().parent
REPORTS = BASE / 'aria_datasets' / 'guitarset' / 'reports'


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ratio(a, b):
    return 100 * a / b if b else None


def root(chord):
    return chord[:-1] if chord.endswith('m') else chord


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def match(expected, predicted, tolerance=.25):
    n, m = len(expected), len(predicted)
    scores = [[(0, 0.)] * (m + 1) for _ in range(n + 1)]
    moves = [bytearray(m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            best, move = scores[i-1][j], 1
            if scores[i][j-1] > best:
                best, move = scores[i][j-1], 2
            delta = abs(expected[i-1] - predicted[j-1])
            if delta <= tolerance + 1e-5:
                count, cost = scores[i-1][j-1]
                candidate = (count+1, cost-delta)
                if candidate >= best:
                    best, move = candidate, 3
            scores[i][j], moves[i][j] = best, move
    pairs = []
    i, j = n, m
    while i and j:
        move = moves[i][j]
        if move == 3:
            pairs.append((expected[i-1], predicted[j-1]))
            i -= 1
            j -= 1
        elif move == 1:
            i -= 1
        else:
            j -= 1
    return pairs[::-1]


def boundaries(segments):
    return [b['start'] for a, b in zip(segments, segments[1:]) if abs(a['end']-b['start']) <= 1e-5 and a['chord'] != b['chord'] and 'U' not in (a['chord'], b['chord'])]


def regions(segments):
    result = []
    for s in segments:
        if s['chord'] == 'U' or not s.get('reviewed', True):
            continue
        if result and abs(result[-1][1]-s['start']) <= 1e-5:
            result[-1][1] = s['end']
        else:
            result.append([s['start'], s['end']])
    return result


def merged(segments):
    result = []
    for s in segments:
        s = dict(s)
        if result and result[-1]['chord'] == s['chord'] and abs(result[-1]['end']-s['start']) <= 1e-5:
            result[-1]['end'] = s['end']
        else:
            result.append(s)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--report', type=Path)
    parser.add_argument('--category', choices=['comp_performed','comp_planned','solo_planned'], default='comp_performed')
    args = parser.parse_args()
    candidates = [p for p in REPORTS.glob('v*/development/full/*/benchmark.json') if load(p).get('complete')]
    path = args.report or (max(candidates, key=lambda p:p.stat().st_mtime) if candidates else None)
    if path is None:
        raise SystemExit('No complete development report found.')
    report = load(path)
    if report.get('split') != 'development' or not report.get('complete'):
        raise SystemExit('A complete development report is required.')
    output = path.parent / ('diagnostics_' + args.category)
    output.mkdir(parents=True, exist_ok=True)
    confusion = Counter()
    durations = []
    timings = []
    confidence = defaultdict(lambda:[0.,0.])
    rows, rhythm_rows, transition_rows = [], [], []
    groups = defaultdict(lambda:[0.,0.])
    for identifier in report['recordings']:
        record = load(REPORTS / 'checkpoints' / report['signature'] / (identifier+'.json'))
        if args.category not in record['evaluations']:
            continue
        ev = record['evaluations'][args.category]
        pred_path = Path(record['prediction_file'])
        if sha(pred_path) != record['prediction_sha256']:
            raise ValueError('Prediction hash mismatch: '+identifier)
        pred = load(pred_path)
        ref = load(ev['reference_file'])
        if pred['source']['sha256'] != record['sha256'] or ref['sha256'] != record['sha256']:
            raise ValueError('Source mismatch: '+identifier)
        expected = ref['segments']
        predicted = pred['chords']
        for a, values in ev['confusion_matrix'].items():
            for b, seconds in values.items():
                confusion[a,b] += seconds
        lengths = [s['end']-s['start'] for s in merged(predicted)]
        durations.extend(lengths)
        valid = regions(expected)
        inside = lambda t: any(a+.25 <= t <= b-.25 for a,b in valid)
        e = [t for t in boundaries(expected) if inside(t)]
        p = [t for t in boundaries(merged(predicted)) if inside(t)]
        pairs = match(e,p)
        for a,b in pairs:
            delta = (b-a)*1000
            timings.append(delta)
            transition_rows.append({'id':identifier,'expected_time':a,'predicted_time':b,'signed_error_ms':delta})
        for s in predicted:
            score = s.get('score')
            if not isinstance(score,(int,float)) or not 0 <= score <= 1:
                continue
            bucket = min(9,int(score*10))
            for r in expected:
                if r['chord'] == 'U' or not r.get('reviewed',True):
                    continue
                overlap = max(0,min(s['end'],r['end'])-max(s['start'],r['start']))
                confidence[bucket][0] += overlap
                confidence[bucket][1] += overlap*(s['chord']==r['chord'])
        metrics = ev['metrics']
        totals = ev['totals']
        rhythm = record['rhythm']
        bpm = rhythm['reference_bpm']
        tempo_band = 'unknown' if bpm is None else 'under_90' if bpm<90 else '90_to_119' if bpm<120 else '120_to_149' if bpm<150 else '150_plus'
        for key,value in [('style',record['style']),('player',record['player']),('tempo',tempo_band)]:
            groups[key,value][0] += totals.get('harmonic',0)
            groups[key,value][1] += totals.get('correct_harmonic',0)
        rows.append({'id':identifier,'style':record['style'],'player':record['player'],'bpm':bpm,'coverage':metrics['annotation_coverage'],'chord_accuracy':metrics['chord_accuracy'],'root_accuracy':metrics['root_accuracy'],'segments':len(lengths),'segments_under_250ms':sum(x<.25 for x in lengths),'median_segment_seconds':statistics.median(lengths) if lengths else None,'expected_transitions':len(e),'predicted_transitions':len(p),'matched_temporal':len(pairs)})
        rhythm_rows.append({'id':identifier,'style':record['style'],'reference_bpm':bpm,'predicted_bpm':rhythm['predicted_bpm'],'relative_error':rhythm['relative_bpm_error'],'adjusted_relative_error':rhythm['adjusted_relative_bpm_error'],'adjusted_factor':rhythm['adjusted_factor'],'beat_f1':(rhythm.get('beats') or {}).get('f1')})
    errors = [{'expected':a,'predicted':b,'seconds':v,'type':'no_chord_or_missing' if a in ('N','OTHER','MISSING') or b in ('N','OTHER','MISSING') else 'quality' if root(a)==root(b) else 'root'} for (a,b),v in confusion.most_common() if a!=b and v>0]
    score_rows = [{'score_min':i/10,'score_max':(i+1)/10,'seconds':v[0],'accuracy':ratio(v[1],v[0])} for i,v in sorted(confidence.items()) if v[0]>0]
    group_rows = [{'dimension':k[0],'group':k[1],'evaluated_chord_seconds':v[0],'accuracy':ratio(v[1],v[0])} for k,v in sorted(groups.items())]
    summary = {'version':'1.0','source_report':str(path),'category':args.category,'recordings':len(rows),'segments':len(durations),'median_segment_seconds':statistics.median(durations) if durations else None,'short_segments_percentage':ratio(sum(x<.25 for x in durations),len(durations)),'matched_temporal':len(timings),'mean_signed_error_ms':statistics.mean(timings) if timings else None,'mean_absolute_error_ms':statistics.mean(map(abs,timings)) if timings else None,'early':sum(x<0 for x in timings),'late':sum(x>0 for x in timings),'error_seconds_by_type':dict(Counter({k:sum(r['seconds'] for r in errors if r['type']==k) for k in {r['type'] for r in errors}})),'tempo_octave_candidates':dict(Counter(str(r['adjusted_factor']) for r in rhythm_rows if r['adjusted_relative_error'] is not None and r['adjusted_relative_error']<=4)),'top_confusions':errors[:20],'score_bins':score_rows,'groups':group_rows}
    for name,data in [('recordings',rows),('confusions',errors),('transitions',transition_rows),('rhythm',rhythm_rows),('confidence',score_rows),('groups',group_rows)]:
        write_csv(output/(name+'.csv'),data)
    (output/'diagnostics.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    try:
        import matplotlib.pyplot as plt
        for name,values,label in [('segment_duration',durations,'Segment duration (seconds)'),('transition_error',timings,'Signed timing error (ms)')]:
            if values:
                fig,ax=plt.subplots()
                ax.hist(values,bins=40)
                ax.set_xlabel(label)
                ax.set_ylabel('Count')
                fig.tight_layout()
                fig.savefig(output/(name+'.png'),dpi=150)
                plt.close(fig)
        if score_rows:
            fig,ax=plt.subplots()
            ax.bar([r['score_min']+.05 for r in score_rows],[r['accuracy'] for r in score_rows],width=.09)
            ax.set(xlabel='Similarity score',ylabel='Observed accuracy (%)',ylim=(0,100))
            fig.tight_layout()
            fig.savefig(output/'confidence.png',dpi=150)
            plt.close(fig)
    except ImportError:
        print('Matplotlib unavailable; JSON and CSV generated.')
    print(json.dumps(summary,indent=2,ensure_ascii=False))
    print('Reports:',output)


if __name__ == '__main__':
    main()
