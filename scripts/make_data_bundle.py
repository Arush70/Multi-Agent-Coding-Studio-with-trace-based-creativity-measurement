"""Build the data archive for the paper's Zenodo dataset record.

Run from the repository root:  python scripts/make_data_bundle.py
Writes ../macs_paper_data_v2.0.zip and ../macs_paper_data_v2.0.sha256.

Included: every session trace, every reference set, all results, the AI-judge
outputs, the search runs and the cost ledger (token counts and prices only).
Left out: response caches, job logs, withdrawn and archived runs, and the
dissertation's rating and calibration folders (not used in the paper).
"""
import hashlib, os, sys, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT.parent / "macs_paper_data_v2.0.zip"
INCLUDE = ["data/traces", "data/reference", "data/results", "data/publishing",
           "data/search", "data/costs/ledger.jsonl", "docs/PUBLISHING_PREREG.md"]
SKIP_NAMES = {".env", ".DS_Store"}

README = """MACS paper data (version 2.0)

Data for "Asking language models to differ restores the exploration that
single answers lose in code generation" (Vishwakarma, Oyelere, Kadams).
Code: https://github.com/Arush70/Multi-Agent-Coding-Studio-with-trace-based-creativity-measurement
(tag v2.0-paper, Zenodo doi:10.5281/zenodo.25704881).

data/traces       one JSONL trace per session (every turn, proposal, test and intervention)
data/reference    per-task reference sets, shared and per model (data/reference/models)
data/results      summaries, statistics, per-model results, mixed-lab and shared-reference analyses
data/publishing   AI-judge outputs (four judges)
data/search       open-problem search runs
data/costs        API cost ledger: model, token counts and price per request

To recompute every statistic, unzip this archive into the root of the code
repository at tag v2.0-paper and follow its README. No model calls are needed.
No human participants or personal data are included.
"""

def files():
    for item in INCLUDE:
        p = ROOT / item
        if p.is_file():
            yield p
        elif p.is_dir():
            for dirpath, _, names in os.walk(p):
                for n in sorted(names):
                    if n not in SKIP_NAMES:
                        yield Path(dirpath) / n
        else:
            print("missing, skipped:", item)

def main():
    n = 0
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        z.writestr("README.txt", README)
        for f in files():
            z.write(f, f.relative_to(ROOT).as_posix())
            n += 1
            if n % 2000 == 0:
                print(n, "files...", flush=True)
    h = hashlib.sha256()
    with open(OUT, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    (OUT.with_suffix(".sha256")).write_text(f"{h.hexdigest()}  {OUT.name}\n")
    print(f"done: {n} files, {OUT.stat().st_size/1e6:.0f} MB -> {OUT}")
    print("sha256", h.hexdigest())

if __name__ == "__main__":
    sys.exit(main())
