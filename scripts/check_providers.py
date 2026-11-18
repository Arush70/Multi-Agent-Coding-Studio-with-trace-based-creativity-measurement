"""Check every hosted model profile with one tiny request before a real run.

    python scripts/check_providers.py                 # every paid profile in config/models.yaml
    python scripts/check_providers.py fable52 gpt62_sol
    python scripts/check_providers.py --spend         # spending so far, per profile, against the caps,
                                                      # and free daily tokens used today

Each check sends "Reply with the word OK." with a 16-token limit, so it costs a fraction of a cent.
A wrong model id, a missing key or a parameter the provider rejects is printed with the
provider's own message, so the config can be fixed before any money is spent on sessions.
Keys are read from the git-ignored .env file and are never printed.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from macs.llm.client import LLMClient, load_dotenv  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("profiles", nargs="*")
    ap.add_argument("--config", default=str(ROOT / "config" / "models.yaml"))
    ap.add_argument("--spend", action="store_true", help="show spending so far and exit")
    a = ap.parse_args()
    load_dotenv(ROOT / ".env")
    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    paid = [n for n, p in cfg["profiles"].items() if (p.get("price_in") or 0) > 0 or (p.get("price_out") or 0) > 0]
    names = a.profiles or paid

    if a.spend:
        total = 0.0
        print(f"{'profile':<18}{'spent $':>10}{'cap $':>10}   free tokens today")
        for n in paid:
            c = LLMClient.from_config(a.config, n)
            s = c.spent_usd(n)
            total += s
            cap = c.profile.budget_usd
            free = ""
            if c.profile.free_tokens_per_day:
                free = (f"{c.free_tokens_used_today():,} of {c.profile.free_tokens_per_day:,} "
                        f"(pool {c.profile.pool}, after: {c.profile.after_free})")
            print(f"{n:<18}{s:>10.2f}{(cap if cap is not None else float('nan')):>10.2f}   {free}")
        overall = cfg.get("budget_usd")
        print(f"{'total':<18}{total:>10.2f}{(overall if overall is not None else float('nan')):>10.2f}")
        return 0

    ok = True
    for n in names:
        c = LLMClient.from_config(a.config, n)
        if not c.profile.api_key:
            print(f"[{n}] no API key: set it in .env ({c.profile.model})")
            ok = False
            continue
        try:
            out = c.chat([{"role": "user", "content": "Reply with the word OK."}],
                         max_tokens=16, temperature=0.0, seed=1, use_cache=False)
            served = out.raw.get("model", c.profile.model)
            print(f"[{n}] OK  model={served}  tokens={out.prompt_tokens}+{out.completion_tokens}  "
                  f"cost=${out.cost_usd:.5f}  reply={out.text.strip()[:30]!r}")
        except Exception as e:  # noqa: BLE001 - report and continue with the next profile
            ok = False
            print(f"[{n}] FAILED: {e}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
