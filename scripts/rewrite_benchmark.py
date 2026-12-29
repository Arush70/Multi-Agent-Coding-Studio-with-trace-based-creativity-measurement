"""A10: does the family measure keep meaning-preserving rewrites together and split different
algorithms? Uses bench/solutions.py (hand-written, tested implementations labelled by each task's
pre-registered known_families) plus three automatic rewrites of every solution."""
import ast, copy, glob, json, sys, itertools
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'bench'))
from solutions import S
from macs.metrics.represent import normalise, ast_features
from macs.tasks.bank import load_task
import importlib.util
spec = importlib.util.spec_from_file_location('v3', ROOT / 'scripts/reanalysis_v3.py'); v3 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v3)

def entry(task): return load_task(glob.glob(str(ROOT / f'tasks/*/{task}'))[0]).entry_point

def rw_helper(src, ep):
    t = ast.parse(src)
    for n in t.body:
        if isinstance(n, ast.FunctionDef) and n.name == ep:
            n.name = f'_{ep}_impl'
    t.body.append(ast.parse(f'def {ep}(*args, **kwargs):\n    return _{ep}_impl(*args, **kwargs)').body[0])
    return ast.unparse(t)

def rw_dead(src, ep):
    t = ast.parse(src)
    for n in t.body:
        if isinstance(n, ast.FunctionDef) and n.name == ep:
            n.body[0:0] = ast.parse('_unused = None\nif False:\n    _unused = 0').body
    return ast.unparse(t)

def rw_guard(src, ep):
    t = ast.parse(src)
    for n in t.body:
        if isinstance(n, ast.FunctionDef) and n.name == ep and n.args.args:
            a = n.args.args[0].arg
            n.body[0:0] = ast.parse(f'if {a} is NotImplemented:\n    raise TypeError("bad input")').body
    return ast.unparse(t)

REWRITES = {'helper': rw_helper, 'dead_code': rw_dead, 'guard': rw_guard}

def check(code, task):
    g = {}
    exec(code, g)
    for tt in load_task(glob.glob(str(ROOT / f'tasks/*/{task}'))[0]).heldout_tests(): exec(tt, g)

def v2_pair_split(a, b, t=3.0):
    X = np.vstack([ast_features(a), ast_features(b)])
    Z = StandardScaler().fit_transform(X)
    return np.linalg.norm(Z[0] - Z[1]) >= t

def run(model='qwen3.5_27b'):
    summ, refdir = v3.MODELS[model]
    Ssum = json.load(open(ROOT / summ))['sessions']
    tidx = v3.trace_index()
    out = {'model': model, 'tasks': {}}
    agg = {th: dict(rw=[], within=[], between=[]) for th in v3.THRESHOLDS}
    agg_v2 = dict(rw=[], within=[], between=[])
    ari = {th: [] for th in v3.THRESHOLDS}; ari_v2 = []
    for task, fams in S.items():
        ep = entry(task)
        items = []   # (family, impl id, kind, normalised code)
        for f, codes in fams.items():
            for i, c in enumerate(codes):
                items.append((f, i, 'orig', normalise(c)))
                for k, fn in REWRITES.items():
                    r = fn(c, ep); check(r, task)
                    items.append((f, i, k, normalise(r)))
        # analysis space for this task: the model's own pooled solutions + reference (as in v3)
        pool = set(v3.ref_codes(refdir, task))
        for s in Ssum:
            if s['task_id'] != task: continue
            p = tidx.get(s['session_id'])
            if not p: continue
            for e in v3.load_events(p):
                if e.get('event') in ('implementation', 'revision') and e.get('content'):
                    try: pool.add(normalise(e['content']))
                    except Exception: pass
        sc = StandardScaler().fit(np.vstack([v3.feats(c) for c in pool]))
        Z = np.vstack([sc.transform(v3.feats(c)[None])[0] for *_, c in items])
        D = np.linalg.norm(Z[:, None] - Z[None], axis=2)
        lab = np.array([f for f, *_ in items])
        for th in v3.THRESHOLDS:
            for a, b in itertools.combinations(range(len(items)), 2):
                fa, ia, ka, _ = items[a]; fb, ib, kb, _ = items[b]
                merged = D[a, b] < th
                if fa == fb and ia == ib: agg[th]['rw'].append(merged)
                elif fa == fb: agg[th]['within'].append(merged)
                else: agg[th]['between'].append(not merged)
            cl = AgglomerativeClustering(n_clusters=None, distance_threshold=th, linkage='average').fit_predict(Z)
            ari[th].append(adjusted_rand_score(lab, cl))
        # registered v2 measure: features standardised within the set, threshold 3
        X2 = np.vstack([ast_features(c) for *_, c in items]); Z2 = StandardScaler().fit_transform(X2)
        cl2 = AgglomerativeClustering(n_clusters=None, distance_threshold=3.0, linkage='average').fit_predict(Z2)
        ari_v2.append(adjusted_rand_score(lab, cl2))
        for a, b in itertools.combinations(range(len(items)), 2):
            fa, ia, ka, ca = items[a]; fb, ib, kb, cb = items[b]
            sp = v2_pair_split(ca, cb)
            if fa == fb and ia == ib: agg_v2['rw'].append(not sp)
            elif fa == fb: agg_v2['within'].append(not sp)
            else: agg_v2['between'].append(sp)
        out['tasks'][task] = {'n_items': len(items), 'families': len(fams)}
    res = {'v3': {str(th): {'rewrite_kept_together': float(np.mean(agg[th]['rw'])),
                            'same_algorithm_kept_together': float(np.mean(agg[th]['within'])),
                            'different_algorithms_split': float(np.mean(agg[th]['between'])),
                            'ARI_vs_known_families': float(np.mean(ari[th]))} for th in v3.THRESHOLDS},
           'v2_registered': {'rewrite_kept_together': float(np.mean(agg_v2['rw'])),
                             'same_algorithm_kept_together': float(np.mean(agg_v2['within'])),
                             'different_algorithms_split': float(np.mean(agg_v2['between'])),
                             'ARI_vs_known_families': float(np.mean(ari_v2))},
           'n': {'tasks': len(S), 'implementations': sum(len(c) for f in S.values() for c in f.values()),
                 'items_with_rewrites': sum(v['n_items'] for v in out['tasks'].values())}}
    out.update(res)
    return out

if __name__ == '__main__':
    od = ROOT / 'data/results/reanalysis_v3'; od.mkdir(parents=True, exist_ok=True)
    allr = {}
    for m in (sys.argv[1:] or ['qwen3.5_27b', 'gpt-6.2-sol']):
        r = run(m); allr[m] = r
        print(m, json.dumps({k: r[k] for k in ('v3', 'v2_registered', 'n')}, indent=1))
    json.dump(allr, open(od / 'rewrite_benchmark.json', 'w'), indent=1)
