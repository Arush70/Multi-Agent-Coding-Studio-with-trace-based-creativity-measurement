"""Analysis behind the MACS protocol, draft 5, 30 December 2026 (first calculation).

Step 1 reads the stored sessions and saves one row per session (diversity of its correct solutions
under each measure). Step 2 gives the contrasts and the per-model results. Step 3 is the power
simulation. A second, separately written calculation is scripts/check_protocol_numbers.py.

    python scripts/protocol_analysis.py out.json          (about 6 minutes)
"""
import ast, importlib.util, io, itertools, json, sys, tokenize, warnings
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from rapidfuzz.distance import Levenshtein
from scipy import stats
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); warnings.simplefilter("ignore")
from macs.metrics.represent import normalise
_s = importlib.util.spec_from_file_location("af", ROOT / "scripts/algorithm_families.py")
af = importlib.util.module_from_spec(_s); _s.loader.exec_module(af); v3 = af.v3
# Most accurate affordable model of each developer in the ordinary-chat sessions (draft 3, section 4)
FIVE = ["gemini-3.8-flash", "gpt-oss_120b", "deepseek-v4.1-flash", "qwen3.5_122b", "llama3.1_8b"]
MEASURES = {"label": 0, "ngram": 1, "text": 2, "clone": 3, "ast": 4}
_c = {}


def rep(c):
    if c not in _c:
        try: t = [x.string for x in tokenize.generate_tokens(io.StringIO(c).readline) if x.string.strip()]
        except Exception: t = c.split()
        sub = Counter()
        def h(n):
            s = type(n).__name__ + "(" + ",".join(h(x) for x in ast.iter_child_nodes(n)) + ")"
            if s.count("(") >= 3: sub[s] += 1
            return s
        try: h(ast.parse(c))
        except Exception: pass
        _c[c] = (t, Counter(zip(t, t[1:], t[2:])), sub, v3.feats(c))
    return _c[c]


def wj(a, b):
    u = sum((a | b).values()); return 1 - (sum((a & b).values()) / u if u else 1)


def sessions():
    lab = af.load_labels(af.PRIMARY); idx = v3.trace_index(); rows = []
    for m in v3.MODELS:
        got = []; pool = defaultdict(set)
        for s in json.load(open(ROOT / v3.MODELS[m][0], encoding="utf-8"))["sessions"]:
            p = idx.get(s["session_id"])
            if "evoeval" in s["task_id"] or s["condition"] not in ("D", "P") or not p: continue
            im = [e for e in v3.load_events(p) if e.get("event") in ("implementation", "revision") and e.get("content")]
            last = {e.get("proposal_id") or f"_{i}": i for i, e in enumerate(im)}; ok = []
            for i in last.values():
                try: c = normalise(im[i]["content"])
                except Exception: continue
                if i < len(s["proposals"]) and s["proposals"][i]["correct"]:
                    l = lab.get(af.key(s["task_id"], c))
                    if l is None: raise SystemExit("label missing: use the Python and black versions the labels were made with")
                    ok.append((c, l)); pool[s["task_id"]].add(c)
            got.append((s, ok))
        sc = {}
        for t, cs in pool.items():
            x = np.std([rep(c)[3] for c in cs], 0); x[x == 0] = 1; sc[t] = x
        for s, ok in got:
            v = []
            for (a, la), (b, lb) in itertools.combinations(ok, 2):
                A, B = rep(a), rep(b)
                v.append((la != lb,) + ((0, 0, 0, 0) if a == b else (wj(A[1], B[1]), Levenshtein.normalized_distance(A[0], B[0]), wj(A[2], B[2]), float(np.linalg.norm((A[3] - B[3]) / sc[s["task_id"]])))))
            rows.append((m, s["task_id"], s["condition"], np.mean(np.array(v, float), 0) if v else None))
    return rows


def wins(x, y):
    z = np.subtract.outer(x, y); return (z > 1e-12).mean() + .5 * (abs(z) <= 1e-12).mean()


def simulate(cell, rate, ms, n, s, keep, min_models=3, reps=2000, seed=1):
    """Studies of n tasks drawn from the old ones. A planned session is usable (two or more correct
    solutions) with the rate seen for that model, task and condition. A task counts if at least
    min_models models have a usable session in both conditions, averaged over those models."""
    rng = np.random.default_rng(seed)
    both = lambda m, t: (m, t, "D") in cell and (m, t, "P") in cell
    pool = [t for t in sorted({t for _, t, _ in cell}) if sum(both(m, t) for m in ms) >= min_models]
    out = np.full((reps, n, len(ms), 2), np.nan); pick = rng.integers(0, len(pool), (reps, n))
    for q, m in enumerate(ms):
        for j, t in enumerate(pool):
            if not both(m, t): continue
            w = np.argwhere(pick == j); side = []
            for c in "DP":
                x = cell[m, t, c]; x = x[rng.integers(0, len(x), (len(w), s))].copy()
                x[rng.random((len(w), s)) > rate[m, t, c]] = np.nan; side.append(x)
            z = side[0][:, :, None] - side[1][:, None]
            p = np.nanmean(np.where(np.isnan(z), np.nan, np.where(z > 1e-12, 1., np.where(abs(z) <= 1e-12, .5, 0.))), (1, 2)) - .5
            p = np.c_[p[:, 0], p[:, 1:].mean(1)]          # labels, and the average of the four surface measures
            p[rng.random(len(w)) < (1 - keep) / 2] *= -1; out[w[:, 0], w[:, 1], q] = p
    k = (~np.isnan(out[..., 0])).sum(2); Y = np.nanmean(out, 2); Y[k < min_models] = np.nan
    N = (~np.isnan(Y[..., 0])).sum(1); c = stats.t.ppf(.975, N - 1)
    t_ = lambda v: np.nanmean(v, 1) / (np.nanstd(v, 1, ddof=1) / np.sqrt(N))
    l, g = t_(Y[..., 0]), t_(Y[..., 1])
    return {"interaction": float((t_(Y[..., 1] - Y[..., 0]) > c).mean()), "reversal": float(((l < -c) & (g > c)).mean()),
            "tasks_kept": float(N.mean()), "pilot_tasks": len(pool)}


def main(out):
    d = defaultdict(list); tot = Counter()
    for m, t, c, v in sessions():
        tot[m, t, c] += 1
        if v is not None: d[m, t, c].append(v)
    rate = {k: len(v) / tot[k] for k, v in d.items()}
    d = {k: np.array(v) for k, v in d.items()}; res = {"share_percent_studio_more_diverse": {}, "power": {}}
    ms = sorted({m for m, t, c in d if c == "P"})
    for k, i in MEASURES.items():
        by = {m: 100 * float(np.mean([wins(d[m, t, "D"][:, i], d[m, t, "P"][:, i]) for q, t, c in d if q == m and c == "D" and (m, t, "P") in d])) for m in ms}
        res["share_percent_studio_more_diverse"][k] = {"all": float(np.mean(list(by.values()))), "five": float(np.mean([by[m] for m in FIVE])), **by}
    S = res["share_percent_studio_more_diverse"]
    S["surface_average"] = {k: float(np.mean([S[m][k] for m in ("ngram", "text", "clone", "ast")])) for k in S["label"]}
    cell = d
    for nm, sel in (("five", FIVE),):
        for keep in (1, .5, .25):
            for n in (40, 60, 80, 100, 120): res["power"][f"{nm} models, effect x{keep}, {n} tasks, 2 sessions"] = simulate(cell, rate, sel, n, 2, keep)
    json.dump(res, open(out, "w"), indent=1); print(json.dumps(res, indent=1))


if __name__ == "__main__": main(sys.argv[1])
