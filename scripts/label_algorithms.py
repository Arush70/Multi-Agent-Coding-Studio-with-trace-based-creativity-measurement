"""Algorithm-family labels for every distinct solution (amendment 2026-12-28, after the referee-style
review). The AST family measure does not track algorithms on a controlled benchmark
(scripts/rewrite_benchmark.py), so each distinct solution is assigned by AI labellers to one of its
task's pre-registered known_families (written before any model output), or to "none of these".
No human data is used.

    python scripts/label_algorithms.py run deepseek_v41_flash --workers 8           # every item
    python scripts/label_algorithms.py run gemini38_flash_openrouter --subset check  # benchmark + sample
    python scripts/label_algorithms.py run gpt62_sol_free --subset check
    python scripts/label_algorithms.py run deepseek_v41_flash --normalised          # round 2, R4
    python scripts/label_algorithms.py run gemini38_flash_openrouter --subset all   # round 2, R6
    python scripts/label_algorithms.py run deepseek_v41_flash --subset hard         # round 2, R3

Items: data/publishing/algorithm_items.jsonl.gz (built from the traces; one line per distinct normalised
solution per task, plus the 224 benchmark items with known labels). Labels go to
data/publishing/algorithm_labels/<profile>.jsonl. Safe to stop and restart: finished items are skipped.
"""
from __future__ import annotations
import argparse, json, re, sys, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
ITEMS = ROOT / 'data/publishing/algorithm_items.jsonl.gz'
OUT = ROOT / 'data/publishing/algorithm_labels'
SYSTEM = ("You are an experienced Python programmer. Read the solution and decide which listed algorithm "
          "it implements. Judge the algorithm, not the coding style: loops versus recursion, helper "
          "functions, variable names, comments and extra checks do not change the algorithm. Reply with "
          "the number of one option on the first line, then at most one sentence.")
_NUM = re.compile(r"\b(\d+)\b")

def families(task_id):
    import glob
    p = glob.glob(str(ROOT / f'tasks/*/{task_id}/task.yaml'))[0]
    out, on = [], False
    for line in open(p, encoding='utf-8'):
        if line.startswith('known_families:'): on = True; continue
        if on:
            m = re.match(r'\s+-\s+(\S+)\s*(?:#\s*(.*))?$', line)
            if m: out.append((m.group(1), (m.group(2) or '').strip()))
            elif line.strip() and not line.startswith(' '): break
    return out

def prompt_for(task_id):
    from macs.analysis.score import task_by_id
    return task_by_id(task_id).prompt.strip()

def ask(client, item, fams, prompt, max_tokens):
    opts = [f"{n.replace('_', ' ')}: {d}" if d else n.replace('_', ' ') for n, d in fams]
    opts.append('none of these: a different algorithm')
    listed = "\n".join(f"{k}. {o}" for k, o in enumerate(opts, 1))
    user = f"Task:\n{prompt}\n\nSolution:\n```python\n{item['code']}\n```\n\nOptions:\n{listed}\n\nReply with one number."
    r = client.chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
                    temperature=0.0, max_tokens=max_tokens, seed=0)
    text = (r.text or '').strip()
    first = next((l for l in text.splitlines() if l.strip()), '')
    m = _NUM.search(first); k = int(m.group(1)) if m else 0
    if 1 <= k <= len(fams): lab = fams[k - 1][0]
    elif k == len(fams) + 1: lab = 'NONE'
    else: lab = None
    return {'key': item['key'], 'task': item['task'], 'label': lab, 'raw': text[:300]}

def cmd_run(a):
    from macs.llm.client import LLMClient
    import gzip
    items = [json.loads(l) for l in gzip.open(ITEMS, 'rt', encoding='utf-8')]
    if a.subset == 'check':
        items = [i for i in items if i.get('bench') or i.get('check_sample') or i.get('hard')]
    elif a.subset == 'hard':
        items = [i for i in items if i.get('bench') or i.get('hard')]
    elif a.subset == 'confirm':
        items = [i for i in items if i.get('confirm')]
    if a.normalised:   # R4: label the code with comments, docstrings and names removed
        from macs.metrics.represent import normalise
        for i in items:
            try: i['code'] = normalise(i['code'])
            except Exception: pass
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / (f'{a.profile}_normalised.jsonl' if a.normalised else f'{a.profile}.jsonl')
    done = set()
    if path.exists():
        for l in open(path, encoding='utf-8'):
            try:
                r = json.loads(l)
                if r.get('label') is not None: done.add(r['key'])
            except ValueError: pass
    todo = [i for i in items if i['key'] not in done]
    print(f'{a.profile}: {len(items)} items, {len(done)} done, {len(todo)} to label', flush=True)
    fam = {t: families(t) for t in {i['task'] for i in items}}
    pr = {t: prompt_for(t) for t in fam}
    local = threading.local(); lock = threading.Lock()
    def client():
        if not hasattr(local, 'c'): local.c = LLMClient.from_config(profile=a.profile)
        return local.c
    fails = 0
    with open(path, 'a', encoding='utf-8') as fh, ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(lambda it: ask(client(), it, fam[it['task']], pr[it['task']], a.max_tokens), i): i for i in todo}
        for n, f in enumerate(as_completed(futs), 1):
            try:
                r = f.result()
            except Exception as e:
                fails += 1
                print('error:', repr(e)[:160], flush=True)
                if fails >= 25: print('too many errors, stopping; run the same command again later'); break
                continue
            with lock:
                fh.write(json.dumps(r) + '\n'); fh.flush()
            if n % 500 == 0: print(f'  {n}/{len(todo)}', flush=True)
    print('done', flush=True)

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run'); r.add_argument('profile'); r.add_argument('--workers', type=int, default=8)
    r.add_argument('--subset', choices=['all', 'check', 'hard', 'confirm'], default='all')
    r.add_argument('--normalised', action='store_true', help='label normalised code (no comments, docstrings or names)'); r.add_argument('--max-tokens', type=int, default=1024)
    a = ap.parse_args()
    if a.cmd == 'run': cmd_run(a)

if __name__ == '__main__':
    main()
