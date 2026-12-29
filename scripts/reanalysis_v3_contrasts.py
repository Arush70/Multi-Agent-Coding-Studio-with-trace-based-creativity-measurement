"""Contrasts for the v3 reanalysis: per-model task-level differences with bootstrap intervals over
tasks, pooled across models with a Hartung-Knapp random-effects model."""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy import stats
ROOT = Path(__file__).resolve().parents[1]
import os
D = ROOT / os.environ.get('V3_DIR', 'data/results/reanalysis_v3')
CON = [('D', 'C'), ('D', 'S'), ('D', 'P'), ('E', 'E_minus')]
rng = np.random.default_rng(1)

def boot(diffs):
    diffs = np.asarray([d for d in diffs if d is not None and not np.isnan(d)])
    if len(diffs) < 3: return None
    b = [rng.choice(diffs, len(diffs)).mean() for _ in range(2000)]
    se = np.std(b, ddof=1)
    return dict(est=float(diffs.mean()), lo=float(np.quantile(b, .025)), hi=float(np.quantile(b, .975)), se=float(se), n=len(diffs))

def hk(ests):
    ests = [e for e in ests if e and e['se'] > 0]
    y = np.array([e['est'] for e in ests]); v = np.array([e['se'] ** 2 for e in ests]); k = len(y)
    w = 1 / v; mu_f = (w * y).sum() / w.sum(); Q = (w * (y - mu_f) ** 2).sum()
    tau2 = max(0, (Q - (k - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
    ws = 1 / (v + tau2); mu = (ws * y).sum() / ws.sum()
    se = np.sqrt((ws * (y - mu) ** 2).sum() / ((k - 1) * ws.sum()))
    q = stats.t.ppf(.975, k - 1)
    I2 = max(0, (Q - (k - 1)) / Q) if Q > 0 else 0
    return dict(est=float(mu), lo=float(mu - q * se), hi=float(mu + q * se), k=k, I2=float(I2),
                n_pos=int((y > 0).sum()))

def task_means(sessions, key, t=None):
    acc = defaultdict(list)
    for s in sessions:
        v = s[key]
        if isinstance(v, dict): v = v.get(str(t))
        if v is None: continue
        acc[(s['task'], s['cond'])].append(v)
    return {k: float(np.mean(v)) for k, v in acc.items()}

def model_contrasts(R, t='3.0'):
    out = {}
    tasks = sorted(R['per_task'])
    for a, b in CON:
        res = {}
        for lab, src in [('matched', 'matched'), ('matched_m3', 'matched3')]:
            d = [R['per_task'][x][src][t].get(a, np.nan) - R['per_task'][x][src][t].get(b, np.nan) for x in tasks]
            res[lab] = boot(d)
        for lab, key in [('families_session', 'fam'), ('cn_dedup', 'cn'), ('unseen', 'unseen'), ('cfam_per_1k', 'cfam_per_1k'), ('v2_cn', 'v2_cn')]:
            tm = task_means(R['sessions'], key, t)
            d = [tm[(x, a)] - tm[(x, b)] for x in tasks if (x, a) in tm and (x, b) in tm]
            res[lab] = boot(d)
        out[f'{a}-{b}'] = res
    return out

if __name__ == '__main__':
    models = sorted(p.stem for p in D.glob('*.json') if p.stem not in ('contrasts',))
    allc = {}; nulls = {}
    for m in models:
        R = json.load(open(D / f'{m}.json'))
        nulls[m] = R['null']
        allc[m] = {t: model_contrasts(R, t) for t in ['2.0', '3.0', '4.0', '6.0']}
    pooled = {}
    for t in ['2.0', '3.0', '4.0', '6.0']:
        pooled[t] = {}
        for a, b in CON:
            key = f'{a}-{b}'; pooled[t][key] = {}
            for lab in ['matched', 'matched_m3', 'families_session', 'cn_dedup', 'unseen', 'cfam_per_1k', 'v2_cn']:
                ests = [allc[m][t][key][lab] for m in models if allc[m][t][key][lab]]
                pooled[t][key][lab] = hk(ests) if len(ests) >= 3 else None
    json.dump({'models': models, 'null': nulls, 'per_model': allc, 'pooled': pooled}, open(D / 'contrasts.json', 'w'), indent=1)
    f = lambda e: '   n/a' if not e else f"{e['est']:+.2f} [{e['lo']:+.2f},{e['hi']:+.2f}] {e.get('n_pos','')}/{e.get('k','')}"
    for t in ['3.0', '6.0', '2.0', '4.0']:
        print(f'\n=== threshold {t}  (null: families among 6 ordinary outputs, mean over models = {np.mean([nulls[m][t] for m in models if nulls[m][t]]):.2f})')
        for key in pooled[t]:
            print(key)
            for lab, e in pooled[t][key].items(): print(f'   {lab:17s} {f(e)}' + (f"  I2={e['I2']:.0%}" if e else ''))
