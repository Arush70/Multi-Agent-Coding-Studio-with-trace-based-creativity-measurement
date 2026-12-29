"""Add the distinct solutions of new sessions to data/publishing/algorithm_items.jsonl.gz.

    python scripts/build_algorithm_items.py --tasks confirm     # the confirmation study (tier 4)

New items are marked confirm=True when their task is in the confirm task set, so that
`label_algorithms.py run <profile> --subset confirm` labels only them.
"""
import argparse, glob, gzip, hashlib, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from macs.metrics.represent import normalise
from macs.tasks.bank import load_bank

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--tasks', default='confirm'); a = ap.parse_args()
    want = {t.id for t in load_bank() if t.task_set == a.tasks}
    path = ROOT / 'data/publishing/algorithm_items.jsonl.gz'
    items = [json.loads(l) for l in gzip.open(path, 'rt', encoding='utf-8')]
    have = {i['key'] for i in items}; added = 0
    key = lambda t, c: hashlib.sha256((t + '\0' + c).encode()).hexdigest()[:24]
    for p in glob.glob(str(ROOT / 'data/traces/*.jsonl')):
        stem = Path(p).stem
        if not any(stem.startswith(t + '-') for t in want): continue
        for line in open(p, encoding='utf-8'):
            try: e = json.loads(line)
            except ValueError: continue
            if e.get('event') in ('implementation', 'revision') and e.get('content'):
                t = stem.split('-')[0]
                try: c = normalise(e['content'])
                except Exception: continue
                k = key(t, c)
                if k not in have:
                    have.add(k); added += 1
                    items.append({'key': k, 'task': t, 'code': e['content'].strip(), 'confirm': True})
    with gzip.open(path, 'wt', encoding='utf-8') as fh:
        for i in items: fh.write(json.dumps(i) + '\n')
    print(f'added {added} items, {len(items)} in total')

if __name__ == '__main__':
    main()
