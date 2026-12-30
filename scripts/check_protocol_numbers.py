"""Second calculation of the headline numbers in the MACS protocol (draft of 29 December 2026).

Written separately from scripts/reanalysis_v3*.py and scripts/algorithm_families.py. It shares only
`normalise` with the project code, because the algorithm labels are stored under a key made from the
normalised program. Everything else (reading sessions, choosing final versions, measures, intervals)
is written again here.

Run from the project folder:  python scripts/check_protocol_numbers.py out.json
"""
import gzip, hashlib, io, json, sys, tokenize
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1] if (Path(__file__).resolve().parents[1] / "macs").exists() else Path(".")
sys.path.insert(0, str(ROOT))
from macs.metrics.represent import normalise

HOSTED = {"claude-fable-5-2": "claude-fable-5-2", "gpt-6.2-sol": "gpt-6.2-sol", "gemini-3.8-flash": "gemini-3.8-flash",
          "deepseek-v4.1-flash": "deepseek-v4.1-flash-nothink"}
OPEN = ["gemma3_12b", "gemma4_31b", "gpt-oss_120b", "granite4.2_8b", "llama3.1_8b", "qwen3.5_122b", "qwen3.5_27b", "qwen3.5_9b"]
FIVE = ["qwen3.5_27b", "gemma3_12b", "deepseek-v4.1-flash", "gemini-3.8-flash", "gpt-oss_120b"]


def summary_path(m):
    return ROOT / "data/results" / (HOSTED[m] if m in HOSTED else f"models/{m}") / "summary.json"


def trigrams(code):
    try:
        t = [x.string for x in tokenize.generate_tokens(io.StringIO(code).readline) if x.string.strip()]
    except (tokenize.TokenError, SyntaxError, IndentationError):
        t = code.split()
    return Counter(tuple(t[i:i + 3]) for i in range(len(t) - 2))


def ngram_distance(a, b):
    keys = set(a) | set(b)
    if not keys:
        return 0.0
    return 1 - sum(min(a[k], b[k]) for k in keys) / sum(max(a[k], b[k]) for k in keys)


def final_solutions(path, proposals, task, labels):
    """Last version of each proposal that was graded correct: [(program, label)]; and number of attempts."""
    versions = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if e.get("event") in ("implementation", "revision") and e.get("content"):
                versions.append((e.get("proposal_id") or f"none{len(versions)}", e["content"]))
    last = {pid: i for i, (pid, _) in enumerate(versions)}
    out = []
    for i in last.values():
        if i < len(proposals) and proposals[i]["correct"]:
            try:
                prog = normalise(versions[i][1])
            except Exception:
                continue
            k = hashlib.sha256((task + "\0" + prog).encode()).hexdigest()[:24]
            out.append((prog, labels[k]))
    return out, len(last)


def main(out_file):
    # Label keys depend on the Python and black versions, because both change how a normalised program is
    # written. So the lookup is rebuilt here from the stored programs, and a missing label stops the script.
    by_key = {}
    for line in open(ROOT / "data/publishing/algorithm_labels/deepseek_v41_flash.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r.get("label"):
            by_key[r["key"]] = r["label"]
    labels = {}
    with gzip.open(ROOT / "data/publishing/algorithm_items.jsonl.gz", "rt", encoding="utf-8") as fh:
        for line in fh:
            i = json.loads(line)
            if i.get("bench") or i["key"] not in by_key:
                continue
            k = hashlib.sha256((i["task"] + "\0" + normalise(i["code"])).encode()).hexdigest()[:24]
            if labels.setdefault(k, by_key[i["key"]]) != by_key[i["key"]]:
                raise SystemExit(f"two labels for one program: {i['key']}")
    sess, missing = [], 0
    grams = {}
    for m in list(HOSTED) + OPEN:
        for s in json.loads(summary_path(m).read_text(encoding="utf-8"))["sessions"]:
            if s["condition"] not in ("D", "P") or "evoeval" in s["task_id"]:
                continue
            p = ROOT / "data/traces" / f"{s['session_id']}.jsonl"
            if not p.exists():
                missing += 1
                continue
            sol, n = final_solutions(p, s["proposals"], s["task_id"], labels)
            pairs = []
            for i in range(len(sol)):
                for j in range(i + 1, len(sol)):
                    (a, la), (b, lb) = sol[i], sol[j]
                    for c in (a, b):
                        if c not in grams:
                            grams[c] = trigrams(c)
                    pairs.append((la, lb, 0.0 if a == b else ngram_distance(grams[a], grams[b])))
            sess.append(dict(model=m, task=s["task_id"], cond=s["condition"], attempts=n, labels=[l for _, l in sol], pairs=pairs))
        print(m, len(sess), flush=True)

    def label_score(s, rule):          # rule for unmatched solutions: remove, one, own
        v = []
        for a, b, _ in s["pairs"]:
            un = (a == "NONE") + (b == "NONE")
            if un == 0: v.append(a != b)
            elif rule == "remove": continue
            elif un == 1: v.append(True)
            else: v.append(rule == "own")
        return float(np.mean(v)) if v else None

    def ngram_score(s):
        return float(np.mean([p[2] for p in s["pairs"]])) if s["pairs"] else None

    def count(s, rule):
        u = s["labels"].count("NONE"); k = len(set(s["labels"]) - {"NONE"})
        return k + {"remove": 0, "one": min(u, 1), "own": u}[rule]

    def table(fd, fp, how, models):
        cell = defaultdict(lambda: ([], []))
        for s in sess:
            if s["model"] in models:
                v = (fd if s["cond"] == "D" else fp)(s)
                if v is not None:
                    cell[s["model"], s["task"]][0 if s["cond"] == "D" else 1].append(v)
        res = {}
        for k, (d, p) in cell.items():
            if d and p:
                if how == "wins":
                    res[k] = 100 * float(np.mean([1.0 if x > y + 1e-12 else 0.5 if abs(x - y) <= 1e-12 else 0.0 for x in d for y in p]))
                else:
                    res[k] = float(np.mean(d) - np.mean(p))
        return res

    def summarise(res, seed=12345, draws=4000):
        models = sorted({m for m, _ in res}); tasks = sorted({t for _, t in res})
        M = np.full((len(models), len(tasks)), np.nan)
        for (m, t), v in res.items():
            M[models.index(m), tasks.index(t)] = v
        rng = np.random.default_rng(seed); w = rng.multinomial(len(tasks), [1 / len(tasks)] * len(tasks), size=draws).astype(float)
        ok = ~np.isnan(M); X = np.where(ok, M, 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            boot = np.nanmean((w @ X.T) / (w @ ok.T.astype(float)), axis=1)
        lo, hi = np.quantile(boot, [.025, .975])
        return dict(estimate=float(np.mean(np.nanmean(M, 1))), low=float(lo), high=float(hi), models=len(models), tasks=len(tasks),
                    by_model={m: float(np.nanmean(M[i])) for i, m in enumerate(models)})

    ALL = list(HOSTED) + OPEN
    L = lambda r: (lambda s: label_score(s, r)); C = lambda r: (lambda s: count(s, r))
    out = {"sessions_used": len(sess), "sessions_without_trace": missing}
    for c in ("D", "P"):
        x = [s for s in sess if s["cond"] == c]; lab = [l for s in x for l in s["labels"]]
        out[f"attempts_per_session_{c}"] = float(np.mean([s["attempts"] for s in x]))
        out[f"unmatched_percent_correct_{c}"] = 100 * lab.count("NONE") / len(lab)
        out[f"sessions_{c}"] = len(x)
    rules = {"removed": ("remove", "remove"), "one_extra": ("one", "one"), "own": ("own", "own")}
    for n, (a, b) in rules.items():
        out[f"label_wins_{n}"] = summarise(table(L(a), L(b), "wins", ALL))
        out[f"count_diff_{n}"] = summarise(table(C(a), C(b), "diff", ALL))
    out["label_wins_best_studio"] = summarise(table(L("own"), L("one"), "wins", ALL))
    out["label_wins_best_prompt"] = summarise(table(L("one"), L("own"), "wins", ALL))
    out["count_diff_best_studio"] = summarise(table(C("own"), C("remove"), "diff", ALL))
    out["count_diff_best_prompt"] = summarise(table(C("remove"), C("own"), "diff", ALL))
    out["ngram_wins"] = summarise(table(ngram_score, ngram_score, "wins", ALL))
    out["ngram_raw_diff"] = summarise(table(ngram_score, ngram_score, "diff", ALL))
    out["label_wins_five"] = summarise(table(L("one"), L("one"), "wins", FIVE))
    out["ngram_wins_five"] = summarise(table(ngram_score, ngram_score, "wins", FIVE))
    # H3: average n-gram distance of a session's pairs, by whether the two solutions use the same algorithm
    def pair_distance(same, leave_out):
        def f(s):
            v = [g for a, b, g in s["pairs"] if (a == b) == same and not (leave_out and "NONE" in (a, b))]
            return float(np.mean(v)) if v else None
        return f
    for name, same in (("different", False), ("same", True)):
        for tag, leave_out in (("unmatched_left_out", True), ("unmatched_included", False)):
            f = pair_distance(same, leave_out)
            out[f"h3_{name}_algorithm_{tag}"] = summarise(table(f, f, "diff", ALL))
    Path(out_file).write_text(json.dumps(out, indent=1), encoding="utf-8")
    for k, v in out.items():
        print(k, v if not isinstance(v, dict) else f"{v['estimate']:.3f} [{v['low']:.3f}, {v['high']:.3f}] models {v['models']} tasks {v['tasks']}")


if __name__ == "__main__":
    main(sys.argv[1])
