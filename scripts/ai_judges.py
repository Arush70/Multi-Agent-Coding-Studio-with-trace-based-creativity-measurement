"""AI judges for the publishing study (pre-registration P6). No human data is read or used.

    python scripts/ai_judges.py run fable52 gpt62_astra deepseek_v41_flash   # ask each judge the 60 pairs
    python scripts/ai_judges.py analyse                                # per judge and across judges

Each judge answers the two questions (more original, more creative) for the 60 frozen pairs of
correct solutions in data/rating/pairs.json, each pair in both orders, at temperature 0. A choice
counts only when both orders agree. Results go to data/publishing/judges/<profile>.json and
data/publishing/judges/summary.json:
  - position consistency of each judge,
  - Spearman rho between each judge's choices and the automatic novelty difference,
  - agreement between judges (mean pairwise Cohen's kappa, Fleiss' kappa) on pairs answered
    consistently.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from macs.rating import analysis, pairs as P  # noqa: E402

OUT = ROOT / "data" / "publishing" / "judges"


def _prompts(pairs):
    return {t: P.task_prompt(t) for t in {p["task_id"] for p in pairs}}


def cmd_run(a):
    from macs.llm.client import LLMClient
    from macs.rating.judge import judge_pairs
    pairs = P.load_pairs(P.RATING_DIR)
    if not pairs:
        raise SystemExit("data/rating/pairs.json not found")
    OUT.mkdir(parents=True, exist_ok=True)
    for prof in a.profiles:
        client = LLMClient.from_config(profile=prof)
        resp, st = judge_pairs(pairs, _prompts(pairs), client, max_tokens=a.max_tokens)
        for r in resp:
            r["rater"] = prof
        (OUT / f"{prof}.json").write_text(json.dumps({"profile": prof, "model": client.profile.model,
                                                      "max_tokens": a.max_tokens,
                                                      "responses": resp, "stats": st}, indent=1), encoding="utf-8")
        print(f"{prof} ({client.profile.model}): {st}")


def cmd_analyse(a):
    pairs = P.load_pairs(P.RATING_DIR)
    files = sorted(p for p in OUT.glob("*.json") if p.name != "summary.json")
    if not files:
        raise SystemExit("no judge results yet: run `run` first")
    judges = [json.loads(p.read_text(encoding="utf-8")) for p in files]
    res = {"judges": {}, "across_judges": None}
    for j in judges:
        r = analysis.analyse(pairs, j["responses"])
        r["stats"] = j["stats"]
        res["judges"][j["profile"]] = {"model": j["model"], **r}
    if len(judges) >= 2:
        combined = [r for j in judges for r in j["responses"]]
        res["across_judges"] = analysis.analyse(pairs, combined)
    out = OUT / "summary.json"
    out.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    for name, r in res["judges"].items():
        st = r["stats"]
        print(f"\n== {name} ({r['model']}): consistent on {st['consistent']} of {st['asked']} answers")
        for q, v in r["questions"].items():
            print(f"  {q:<9} rho={v['spearman_rho']} CI={v['rho_ci']}")
    if res["across_judges"]:
        print("\n== across judges")
        for q, v in res["across_judges"]["questions"].items():
            print(f"  {q:<9} mean Cohen kappa={v['mean_cohen_kappa']}  Fleiss kappa={v['fleiss_kappa']}  "
                  f"majority rho={v['spearman_rho']}")
    print(f"\nwritten: {out}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("profiles", nargs="+")
    r.add_argument("--max-tokens", type=int, default=2048,
                   help="output limit per answer; reasoning models need room to think before the letter "
                        "(amendment 2026-12-26; the submission's local judge used 60)")
    r.set_defaults(fn=cmd_run)
    s = sub.add_parser("analyse")
    s.set_defaults(fn=cmd_analyse)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
