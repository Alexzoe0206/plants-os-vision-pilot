"""Repository checks run by CI on every push: data split integrity and estimate reproducibility (CPU only, no downloads)."""
import csv, gzip, json, os, subprocess, sys
from collections import Counter

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
fails = []
def check(cond, msg):
    print(('PASS ' if cond else 'FAIL ') + msg)
    if not cond:
        fails.append(msg)

manifest = [json.loads(l) for l in gzip.open(os.path.join(ROOT, 'data/manifest.jsonl.gz'), 'rt') if l.strip()]
splits = {}
for s in ('train', 'val', 'test'):
    with open(os.path.join(ROOT, f'data/split_{s}.csv'), newline='') as f:
        splits[s] = list(csv.DictReader(f))
    m = [(r['path'], r['label'], r['leaf_id'], r['sha256']) for r in manifest if r['split'] == s]
    c = [(r['path'], r['label'], r['leaf_id'], r['sha256']) for r in splits[s]]
    check(m == c, f'{s}: CSV rows identical to manifest ({len(c)} rows)')
    check(all(len(r['sha256']) == 64 for r in splits[s]), f'{s}: every row has a SHA-256')
check({len({r["label"] for r in v}) for v in splits.values()} == {29}, 'all splits have the same 29 classes')
leaves = {s: {r['leaf_id'] for r in v} for s, v in splits.items()}
check(not (leaves['train'] & leaves['val'] or leaves['train'] & leaves['test'] or leaves['val'] & leaves['test']),
      'no leaf group appears in two splits')
shas = Counter(r['sha256'] for v in splits.values() for r in v)
check(max(shas.values()) == 1, 'no image file appears twice')
check(sum(len(v) for v in splits.values()) == 40483, 'total images = 40,483')

out = subprocess.run([sys.executable, os.path.join(ROOT, 'src/gpu_estimate.py')], capture_output=True, text=True, check=True).stdout
est, pub = json.loads(out), json.load(open(os.path.join(ROOT, 'results/gpu_estimate.json')))
check(est['total_estimate'] == pub['total_estimate'], f"GPU-hour estimate reproduces ({est['total_estimate']} h)")

for d in ('src', 'vlm', 'tests', 'tools'):
    for fn in sorted(os.listdir(os.path.join(ROOT, d))):
        if fn.endswith('.py'):
            r = subprocess.run([sys.executable, '-m', 'py_compile', os.path.join(ROOT, d, fn)], capture_output=True, text=True)
            check(r.returncode == 0, f'compiles: {d}/{fn}')

print(f'{len(fails)} failed')
sys.exit(1 if fails else 0)
