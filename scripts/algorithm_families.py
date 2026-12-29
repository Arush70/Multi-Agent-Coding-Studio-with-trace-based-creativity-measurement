"""Algorithm families from AI labels (amendment 2026-12-28). Each distinct solution carries the
DeepSeek label (one of the task's pre-registered known_families, or NONE). Outcomes per session and
at matched m, contrasts per model with bootstrap intervals over tasks, pooled with Hartung-Knapp.
NONE is counted as one extra family (conservative); a sensitivity analysis drops NONE solutions.
Also: labeller accuracy on the rewrite benchmark, agreement between labellers, coverage of the
pre-registered families (A8)."""
import json, gzip, hashlib, sys, importlib.util
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from macs.metrics.represent import normalise
from macs.metrics.diversity import rarefaction
spec = importlib.util.spec_from_file_location('v3', ROOT / 'scripts/reanalysis_v3.py'); v3 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v3)
spec = importlib.util.spec_from_file_location('c3', ROOT / 'scripts/reanalysis_v3_contrasts.py'); c3 = importlib.util.module_from_spec(spec); spec.loader.exec_module(c3)
spec = importlib.util.spec_from_file_location('lab', ROOT / 'scripts/label_algorithms.py'); lab = importlib.util.module_from_spec(spec); spec.loader.exec_module(lab)
L = ROOT / 'data/publishing/algorithm_labels'
OUT = ROOT / 'data/results/algorithm_families'
key = lambda t, c: hashlib.sha256((t + '\0' + c).encode()).hexdigest()[:24]
PRIMARY = 'deepseek_v41_flash'
CON = c3.CON

def load_labels(p):
    out = {}
    if (L / f'{p}.jsonl').exists():
        for l in open(L / f'{p}.jsonl', encoding='utf-8'):
            try: r = json.loads(l)
            except ValueError: continue
            if r.get('label'): out[r['key']] = r['label']
    return out

def kappa(a, b):
    ks = [k for k in a if k in b]
    if not ks: return None, 0
    x = [a[k] for k in ks]; y = [b[k] for k in ks]
    cats = sorted(set(x) | set(y)); po = np.mean([i == j for i, j in zip(x, y)])
    cx, cy = Counter(x), Counter(y); pe = sum(cx[c] * cy[c] for c in cats) / len(ks) ** 2
    return float((po - pe) / (1 - pe)) if pe < 1 else 1.0, len(ks)

def validation(items):
    labs = {p.stem: load_labels(p.stem) for p in L.glob('*.jsonl')}
    bench = {k: i for k, i in items.items() if i.get('bench')}
    acc = {}
    for p, d in labs.items():
        ks = [k for k in bench if k in d]
        acc[p] = dict(n=len(ks), accuracy=float(np.mean([d[k] == bench[k]['truth'] for k in ks])) if ks else None,
                      rewrites_same_label_as_original=None)
        # consistency: rewrite gets the same label as its original
        grp = defaultdict(dict)
        for k in ks: grp[(bench[k]['task'], bench[k]['truth'], bench[k]['impl'])][bench[k]['kind']] = d[k]
        same = [g['orig'] == v for g in grp.values() if 'orig' in g for kk, v in g.items() if kk != 'orig']
        acc[p]['rewrites_same_label_as_original'] = float(np.mean(same)) if same else None
    agree = {}
    names = sorted(labs)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            sample = {k: v for k, v in labs[a].items() if not items.get(k, {}).get('bench')}
            k_, n = kappa(sample, labs[b]); agree[f'{a} vs {b}'] = dict(kappa=k_, n=n,
                agreement=float(np.mean([labs[a][k] == labs[b][k] for k in sample if k in labs[b]])) if n else None)
    return acc, agree

def analyse(name, tidx, labels, drop_none=False):
    summ, _ = v3.MODELS[name]
    S = json.load(open(ROOT / summ))['sessions']
    rows = []; missing = 0
    for s in S:
        if 'evoeval' in s['task_id']: continue
        p = tidx.get(s['session_id'])
        if not p: continue
        ev = v3.load_events(p)
        impls = [e for e in ev if e.get('event') in ('implementation', 'revision') and e.get('content')]
        last = {}
        for i, e in enumerate(impls): last[e.get('proposal_id') or f'_{i}'] = i
        sols = []
        for _, i in last.items():
            try: c = normalise(impls[i]['content'])
            except Exception: continue
            lb = labels.get(key(s['task_id'], c))
            if lb is None: missing += 1; continue
            if drop_none and lb == 'NONE': continue
            corr = bool(s['proposals'][i]['correct']) if i < len(s['proposals']) else False
            sols.append((lb, corr))
        rows.append(dict(task=s['task_id'], cond=s['condition'], tokens=s.get('tokens') or 0,
                         alg=len({l for l, _ in sols}), alg_correct=len({l for l, ok in sols if ok}),
                         sols=sols))
    by = defaultdict(list)
    for r in rows: by[r['task']].append(r)
    rng = np.random.default_rng(0); per_task = {}
    for t, rs in by.items():
        labs = defaultdict(list); labs_c = defaultdict(list)
        for r in rs:
            for l, ok in r['sols']:
                labs[r['cond']].append(l)
                if ok: labs_c[r['cond']].append(l)
        if not labs: continue
        m = min(len(v) for v in labs.values())
        if m == 0: continue
        enc = {l: i for i, l in enumerate(sorted({l for v in labs.values() for l in v}))}
        per_task[t] = dict(m=m, matched={c: float(rarefaction(np.array([enc[l] for l in v]), rng)[m - 1]) for c, v in labs.items()},
                           observed={c: sorted(set(v)) for c, v in labs.items()},
                           observed_correct={c: sorted(set(v)) for c, v in labs_c.items()})
    return rows, per_task, missing

def contrasts(rows, per_task):
    out = {}
    tasks = sorted(per_task)
    def tm(k):
        acc = defaultdict(list)
        for r in rows:
            v = r[k] if k != 'eff' else (r['alg_correct'] / (r['tokens'] / 1000) if r['tokens'] else None)
            if v is not None: acc[(r['task'], r['cond'])].append(v)
        return {kk: float(np.mean(v)) for kk, v in acc.items()}
    T = {k: tm(k) for k in ['alg', 'alg_correct', 'eff']}
    for a, b in CON:
        res = {'matched': c3.boot([per_task[t]['matched'].get(a, np.nan) - per_task[t]['matched'].get(b, np.nan) for t in tasks])}
        for k in T:
            res[k] = c3.boot([T[k][(t, a)] - T[k][(t, b)] for t in tasks if (t, a) in T[k] and (t, b) in T[k]])
        out[f'{a}-{b}'] = res
    return out

if __name__ == '__main__':
    seeds6 = '--seeds6' in sys.argv
    if seeds6:
        for k in ['claude-fable-5-2', 'gpt-6.2-sol', 'gemini-3.8-flash', 'deepseek-v4.1-flash']:
            v3.MODELS[k] = (v3.MODELS[k][0].replace('summary.json', 'summary_seeds1-6.json'), v3.MODELS[k][1])
    OUT.mkdir(parents=True, exist_ok=True)
    items = {json.loads(l)['key']: json.loads(l) for l in gzip.open(ROOT / 'data/publishing/algorithm_items.jsonl.gz', 'rt')}
    acc, agree = validation(items)
    labels = load_labels(PRIMARY)
    tidx = v3.trace_index()
    res = {'validation': acc, 'agreement': agree, 'per_model': {}, 'sensitivity_drop_none': {}, 'coverage': {}}
    for m in v3.MODELS:
        rows, pt, miss = analyse(m, tidx, labels)
        res['per_model'][m] = dict(contrasts=contrasts(rows, pt), unlabelled=miss,
                                   none_share=float(np.mean([l == 'NONE' for r in rows for l, _ in r['sols']])))
        rows2, pt2, _ = analyse(m, tidx, labels, drop_none=True)
        res['sensitivity_drop_none'][m] = contrasts(rows2, pt2)
        cov = {}
        for t, d in pt.items():
            fams = [f for f, _ in lab.families(t)]
            cov[t] = {c: len([f for f in fams if f in d['observed'].get(c, [])]) / len(fams) for c in d['observed']}
        res['coverage'][m] = cov
        print(m, 'unlabelled', miss, flush=True)
    pooled = {}
    for part in ['per_model', 'sensitivity_drop_none']:
        pooled[part] = {}
        for a, b in CON:
            kk = f'{a}-{b}'; pooled[part][kk] = {}
            for o in ['matched', 'alg', 'alg_correct', 'eff']:
                ests = [(res[part][m]['contrasts'] if part == 'per_model' else res[part][m])[kk][o] for m in v3.MODELS]
                ests = [e for e in ests if e]
                pooled[part][kk][o] = c3.hk(ests) if len(ests) >= 3 else None
    res['pooled'] = pooled
    # coverage summary: mean share of pre-registered families seen, per condition, over models and tasks
    cs = defaultdict(list)
    for m, cov in res['coverage'].items():
        for t, d in cov.items():
            for c, v in d.items(): cs[c].append(v)
    res['coverage_summary'] = {c: float(np.mean(v)) for c, v in cs.items()}
    json.dump(res, open(OUT / ('summary_seeds6.json' if seeds6 else 'summary.json'), 'w'), indent=1)
    f = lambda e: '   n/a' if not e else f"{e['est']:+.2f} [{e['lo']:+.2f},{e['hi']:+.2f}] {e['n_pos']}/{e['k']} I2={e['I2']:.0%}"
    print('validation', json.dumps(acc, indent=0)); print('agreement', json.dumps(agree, indent=0))
    for part in pooled:
        print('\n==', part)
        for kk, d in pooled[part].items():
            print(kk); [print(f'   {o:12s} {f(e)}') for o, e in d.items()]
    print('coverage of pre-registered families', {c: round(v, 2) for c, v in res['coverage_summary'].items()})
    print('NONE share', {m: round(res['per_model'][m]['none_share'], 2) for m in res['per_model']})
