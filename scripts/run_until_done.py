#!/usr/bin/env python
"""Run an experiment again and again until every session is done.

run_experiment.py already skips finished sessions and retries failed ones, but it stops after
six failures in a row (a provider down, a daily free-tier limit, the network gone). This wrapper
starts it again after a pause, as many times as needed, and stops only when the plan has 0
sessions left to run. On Windows it also keeps the computer awake while it runs.

    python scripts/run_until_done.py --pause-min 20 -- --tasks all --conditions D --seeds 1-3 --profile mixed_lab

Everything after "--" is passed to run_experiment.py unchanged. Stop it with Ctrl+C at any time;
starting it again carries on where it stopped.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = [sys.executable, str(ROOT / "scripts" / "run_experiment.py")]


def keep_awake(on: bool) -> None:
    """Ask Windows not to sleep while the run is going (no effect elsewhere)."""
    if sys.platform != "win32":
        return
    import ctypes
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
    ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0))


def remaining(args: list[str]) -> int | None:
    out = subprocess.run(RUN + args + ["--dry-run"], capture_output=True, text=True, cwd=ROOT).stdout
    m = re.search(r"(\d+) to run", out)
    return int(m.group(1)) if m else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pause-min", type=float, default=20, help="minutes to wait before starting again")
    ap.add_argument("--max-rounds", type=int, default=200)
    ap.add_argument("rest", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    args = [x for x in a.rest if x != "--"]
    keep_awake(True)
    try:
        for rnd in range(1, a.max_rounds + 1):
            left = remaining(args)
            stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
            if left == 0:
                print(f"[{stamp}] all sessions done.")
                return
            print(f"\n[{stamp}] round {rnd}: {left if left is not None else '?'} session(s) to run", flush=True)
            subprocess.run(RUN + args, cwd=ROOT)
            left = remaining(args)
            if left == 0:
                print(f"[{datetime.now():%Y-%m-%d %H:%M}] all sessions done.")
                return
            print(f"[{datetime.now():%Y-%m-%d %H:%M}] {left} left; waiting {a.pause_min:g} min, then carrying on "
                  f"(Ctrl+C to stop; starting again later also carries on).", flush=True)
            time.sleep(a.pause_min * 60)
    except KeyboardInterrupt:
        print("\nstopped; run the same command again to carry on.")
    finally:
        keep_awake(False)


if __name__ == "__main__":
    main()
