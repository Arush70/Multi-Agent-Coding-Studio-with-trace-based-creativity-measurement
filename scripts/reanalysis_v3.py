"""Reanalysis after the referee-style report (v3 measures). Uses only stored traces, references and
recorded correctness; no model calls and no code execution.

Changes from the v2 measures:
  families   strategy proposals only (one solution per proposal id, its last version; revisions are
             not new solutions), features with the line count dropped and counts log1p-transformed,
             scaled ONCE per task (fitted on that model's pooled unique solutions for the task, all
             conditions), then average-linkage at a threshold swept over THRESHOLDS.
  null       the same family measure applied to draws of the model's own ordinary (reference) output.
  matched    rarefaction to m = smallest condition count, and to a common m = 3 for every model.
  novelty    duplicate-aware: Euclidean kNN distance in the same fixed space against the UNIQUE
             reference solutions; novel = beyond the 90th percentile of the unique reference's
             leave-one-out distances. Tasks with fewer than 6 unique reference solutions are excluded
             from novelty. Also reported: unseen rate = share of solutions identical to no reference.
  compute    correct families per 1,000 tokens per session.
"""
import json, glob, sys, os
from collections import defaultdict
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from macs.metrics.represent import normalise, ast_features
from macs.metrics.diversity import rarefaction

THRESHOLDS = [2.0, 3.0, 4.0, 6.0]
MAIN = 3.0
LINE_IDX = 12
BINARY = {11, 13, 14, 15, 16, 17, 18, 19}
MODELS = {  # name: (summary, reference dir)
 'claude-fable-5-2': ('data/results/claude-fable-5-2/summary.json', 'claude-fable-5-2'),
 'gpt-6.2-sol': ('data/results/gpt-6.2-sol/summary.json', 'gpt-6.2-sol'),
 'gemini-3.8-flash': ('data/results/gemini-3.8-flash/summary.json', 'gemini-3.8-flash'),
 'deepseek-v4.1-flash': ('data/results/deepseek-v4.1-flash-nothink/summary.json', 'deepseek-v4.1-flash-1017-nothink'),
}
for m in ['gemma3_12b','gemma4_31b','gpt-oss_120b','granite4.2_8b','llama3.1_8b','qwen3.5_122b','qwen3.5_27b','qwen3.5_9b']:
    MODELS[m] = (f'data/results/models/{m}/summary.json', m)

def feats(code):
    f = ast_features(code)
    f = np.delete(f, LINE_IDX)
    idx = [i for i in range(len(f))]
    out = f.copy()
    for j, i in enumerate([i for i in range(26) if i != LINE_IDX]):
        if i not in BINARY:
            out[j] = np.log1p(f[j])
    return out

def cluster(X, t):
    if len(X) < 2: return np.zeros(len(X), int)
    return AgglomerativeClustering(n_clusters=None, distance_threshold=t, linkage='average').fit_predict(X)

def trace_index():
    idx = {}
    for p in glob.glob(str(ROOT / 'data/traces/*.jsonl')):
        idx[Path(p).stem] = p
    return idx

def load_events(p):
    ev = []
    with open(p, encoding='utf-8') as fh:
        for l in fh:
            try: ev.append(json.loads(l))
            except ValueError: pass
    return ev

def ref_codes(refdir, task):
    p = ROOT / 'data/reference/models' / refdir / f'{task}.jsonl'
    out = []
    if p.exists():
        for l in open(p, encoding='utf-8'):
            try: c = json.loads(l).get('code')
            except ValueError: continue
            if c:
                try: out.append(normalise(c))
                except Exception: pass
    return out[:100]

def analyse(name, tidx, out_dir):
    summ_path, refdir = MODELS[name]
    S = json.load(open(ROOT / summ_path))
    sessions = [s for s in S['sessions'] if 'evoeval' not in s['task_id']]
    rows = []      # per session
    by_task = defaultdict(list)
    for s in sessions:
        p = tidx.get(s['session_id'])
        if not p: continue
        ev = load_events(p)
        impls = [e for e in ev if e.get('event') in ('implementation', 'revision') and e.get('content')]
        last = {}
        for i, e in enumerate(impls):
            pid = e.get('proposal_id') or f'_{i}'
            last[pid] = i                       # last version of each proposal
        sols = []
        for pid, i in last.items():
            corr = s['proposals'][i]['correct'] if i < len(s['proposals']) else None
            try:
                code = normalise(impls[i]['content'])
                sols.append((code, bool(corr)))
            except Exception:
                continue
        r = dict(sid=s['session_id'], task=s['task_id'], cond=s['condition'], seed=s.get('seed'),
                 tokens=s.get('tokens') or 0, n_raw=len(impls), n_strat=len(last), sols=sols,
                 v2_fam=s.get('families'), v2_cn=s.get('correct_and_novel_rate'))
        rows.append(r); by_task[s['task_id']].append(r)
    res = {'model': name, 'per_task': {}, 'null': {}, 'sessions': []}
    nullsum = {t: [] for t in THRESHOLDS}
    rng = np.random.default_rng(0)
    for task, rs in sorted(by_task.items()):
        codes = [c for r in rs for c, _ in r['sols']]
        refs = ref_codes(refdir, task)
        uniq = sorted(set(codes) | set(refs))
        if not uniq: continue
        F = {c: feats(c) for c in uniq}
        sc = StandardScaler().fit(np.vstack([F[c] for c in uniq] * (2 if len(uniq) < 2 else 1)))
        Z = {c: sc.transform(F[c][None])[0] for c in uniq}
        # null: families among 6 draws of ordinary output
        if len(refs) >= 6:
            R = np.vstack([Z[c] for c in refs])
            for t in THRESHOLDS:
                nullsum[t].append(np.mean([len(set(cluster(R[rng.choice(len(R), 6, replace=False)], t)))
                                           for _ in range(30)]))
        # novelty reference
        ur = sorted(set(refs)); novel_ok = len(ur) >= 6
        if novel_ok:
            RU = np.vstack([Z[c] for c in ur]); k = 5
            D = np.linalg.norm(RU[:, None] - RU[None], axis=2); np.fill_diagonal(D, np.inf)
            loo = np.sort(D, 1)[:, :k].mean(1); cut = np.quantile(loo, 0.9)
        refset = set(refs)
        # per session
        for r in rs:
            X = np.vstack([Z[c] for c, _ in r['sols']]) if r['sols'] else np.zeros((0, 25))
            corr = np.array([ok for _, ok in r['sols']], bool)
            r['fam'] = {t: (len(set(cluster(X, t))) if len(X) else 0) for t in THRESHOLDS}
            r['fam_correct'] = {t: (len(set(cluster(X[corr], t))) if corr.sum() else 0) for t in THRESHOLDS}
            r['unseen'] = float(np.mean([c not in refset for c, _ in r['sols']])) if r['sols'] else None
            if novel_ok and len(X):
                d = np.sort(np.linalg.norm(X[:, None] - RU[None], axis=2), 1)[:, :k].mean(1)
                nov = d > cut
                r['cn'] = float((nov & corr).mean()); r['nov'] = float(nov.mean())
            else:
                r['cn'] = r['nov'] = None
            r['cfam_per_1k'] = {t: r['fam_correct'][t] / (r['tokens'] / 1000) if r['tokens'] else None for t in THRESHOLDS}
        # matched families (pooled per task, fixed space)
        allX, owner = [], []
        for r in rs:
            for c, _ in r['sols']:
                allX.append(Z[c]); owner.append(r['cond'])
        if not allX: continue
        allX = np.vstack(allX); owner = np.array(owner)
        counts = {c: int((owner == c).sum()) for c in set(owner)}
        m = min(counts.values())
        pt = {'m': m, 'counts': counts, 'matched': {}, 'matched3': {}, 'n_unique_ref': len(ur), 'n_ref': len(refs)}
        for t in THRESHOLDS:
            lab = cluster(allX, t)
            pt['matched'][t] = {c: float(rarefaction(lab[owner == c], rng)[m - 1]) for c in counts}
            pt['matched3'][t] = {c: float(rarefaction(lab[owner == c], rng)[min(3, counts[c]) - 1]) for c in counts}
        res['per_task'][task] = pt
    res['null'] = {t: (float(np.mean(v)) if v else None) for t, v in nullsum.items()}
    for r in rows:
        if 'fam' not in r: continue
        res['sessions'].append({k: r[k] for k in ['sid','task','cond','seed','tokens','n_raw','n_strat','fam','fam_correct','unseen','cn','nov','cfam_per_1k','v2_fam','v2_cn']})
    json.dump(res, open(out_dir / f'{name}.json', 'w'))
    return res

if __name__ == '__main__':
    out = ROOT / 'data/results/reanalysis_v3'
    if '--seeds6' in sys.argv:   # hosted tutor with seeds 1-6 (amendment 2026-12-28)
        sys.argv.remove('--seeds6')
        out = ROOT / 'data/results/reanalysis_v3_seeds6'
        for k in ['claude-fable-5-2', 'gpt-6.2-sol', 'gemini-3.8-flash', 'deepseek-v4.1-flash']:
            MODELS[k] = (MODELS[k][0].replace('summary.json', 'summary_seeds1-6.json'), MODELS[k][1])
    out.mkdir(parents=True, exist_ok=True)
    tidx = trace_index()
    names = sys.argv[1:] or list(MODELS)
    for n in names:
        r = analyse(n, tidx, out)
        print(n, 'sessions', len(r['sessions']), 'tasks', len(r['per_task']), 'null', r['null'], flush=True)
