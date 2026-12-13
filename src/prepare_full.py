"""Plants OS full PlantVillage (color) preparation — leaf-grouped, hashed, deduplicated.

Usage: python3 -I prepare_full.py <pv_repo_root> <leaf_map.json> <author_train.txt> <author_test.txt> <out_dir> [img_size]

- Uses the author's train/test lists; test comes only from author test.
- Validation = ~10% of leaf groups per class from author train (seeded SHA-256 order).
- Images whose leaf ID cannot be uniquely confirmed are excluded (no fallback IDs).
- Leaves appearing in both author train and author test are excluded from both.
- Exact file duplicates and identical decoded-RGB duplicates are kept only once (first by split priority test>val>train is NOT used;
  instead any duplicate across splits is dropped from all but test, to avoid leakage into evaluation).
- Writes manifest.jsonl, split summary, and uint8 tensors (N,S,S,3) per split as .npy for training.
"""
import hashlib, io, json, sys, time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

SEED = 'plants-os-full-plantvillage-v5-20261213'
VAL_FRACTION = 0.10


def sha(b):
    return hashlib.sha256(b).hexdigest()


def confirmed_leaf(path, leaf_map):
    parts = path.split('/')
    if len(parts) != 4 or parts[:2] != ['raw', 'color']:
        return None
    label, filename = parts[2:]
    name = filename.replace('_final_masked', '').split('___')[-1].split('copy')[0]
    for suffix in ('.jpg', '.JPG', '.png', '.PNG', '.jpeg', '.JPEG'):
        name = name.replace(suffix, '')
    choices = sorted(set(x for x in leaf_map.get(name.strip().lower(), []) if x.startswith(label + ':::')))
    return choices[0] if len(choices) == 1 else None


def load(args):
    root, rel, size = args
    raw = (Path(root) / rel).read_bytes()
    try:
        im = Image.open(io.BytesIO(raw)).convert('RGB')
        w, h = im.size
        pix = sha(im.tobytes())
        arr = np.asarray(im.resize((size, size), Image.BILINEAR), dtype=np.uint8)
        return rel, sha(raw), pix, len(raw), w, h, arr, None
    except Exception as e:  # keep a record of decode failures
        return rel, sha(raw), None, len(raw), 0, 0, None, repr(e)


def main():
    root, leaf_map_p, tr_p, te_p, out = sys.argv[1:6]
    size = int(sys.argv[6]) if len(sys.argv) > 6 else 96
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    if (out / 'manifest.jsonl').exists():
        raise SystemExit('refusing to overwrite an existing frozen manifest')
    t0 = time.time()
    leaf_map = json.loads(Path(leaf_map_p).read_text())
    author = {'train': [l.strip() for l in open(tr_p) if l.strip()], 'test': [l.strip() for l in open(te_p) if l.strip()]}
    excluded = Counter()
    rows = []
    for split, paths in author.items():
        for p in paths:
            leaf = confirmed_leaf(p, leaf_map)
            if leaf is None:
                excluded[f'{split}_unconfirmed_leaf'] += 1
                continue
            rows.append({'author_split': split, 'path': p, 'label': p.split('/')[2], 'leaf_id': leaf})
    leaves_by_split = defaultdict(set)
    for r in rows:
        leaves_by_split[r['author_split']].add(r['leaf_id'])
    cross = leaves_by_split['train'] & leaves_by_split['test']
    rows2 = []
    for r in rows:
        if r['leaf_id'] in cross:
            excluded[f"{r['author_split']}_cross_split_leaf"] += 1
        else:
            rows2.append(r)
    # validation leaves: per class, lowest seeded hash ~10% of train leaf groups
    train_leaves = defaultdict(set)
    for r in rows2:
        if r['author_split'] == 'train':
            train_leaves[r['label']].add(r['leaf_id'])
    val_leaves = set()
    for label, ls in train_leaves.items():
        ordered = sorted(ls, key=lambda x: sha((SEED + '|' + x).encode()))
        k = max(1, round(len(ordered) * VAL_FRACTION))
        val_leaves.update(ordered[:k])
    for r in rows2:
        r['split'] = 'test' if r['author_split'] == 'test' else ('val' if r['leaf_id'] in val_leaves else 'train')

    with ProcessPoolExecutor(2) as ex:
        results = list(ex.map(load, [(root, r['path'], size) for r in rows2], chunksize=256))
    arrays = {}
    for r, res in zip(rows2, results):
        _, fh, ph, nb, w, h, arr, err = res
        r.update(sha256=fh, rgb_pixel_sha256=ph, bytes=nb, width=w, height=h, decode_error=err)
        arrays[r['path']] = arr
    # dedupe: process test first, then val, then train; drop any later duplicate
    seen_f, seen_p, kept = set(), set(), []
    prio = {'test': 0, 'val': 1, 'train': 2}
    for r in sorted(rows2, key=lambda r: (prio[r['split']], r['path'])):
        if r['decode_error']:
            excluded['decode_error'] += 1; continue
        if r['sha256'] in seen_f or r['rgb_pixel_sha256'] in seen_p:
            excluded[f"{r['split']}_duplicate_content"] += 1; continue
        seen_f.add(r['sha256']); seen_p.add(r['rgb_pixel_sha256']); kept.append(r)
    labels = sorted({r['label'] for r in kept})
    lab_idx = {l: i for i, l in enumerate(labels)}
    summary = {'seed': SEED, 'image_size_cached': size, 'classes': labels, 'num_classes': len(labels),
               'author_rows': {k: len(v) for k, v in author.items()}, 'excluded': dict(excluded),
               'cross_split_author_leaves': len(cross), 'splits': {}}
    for split in ('train', 'val', 'test'):
        part = sorted([r for r in kept if r['split'] == split], key=lambda r: r['path'])
        X = np.stack([arrays[r['path']] for r in part])
        y = np.array([lab_idx[r['label']] for r in part], dtype=np.int64)
        np.save(out / f'{split}_x.npy', X); np.save(out / f'{split}_y.npy', y)
        summary['splits'][split] = {'images': len(part), 'leaf_groups': len({r['leaf_id'] for r in part}),
                                    'bytes_original': sum(r['bytes'] for r in part),
                                    'class_counts': dict(Counter(r['label'] for r in part)),
                                    'tensor_sha256': sha((out / f'{split}_x.npy').read_bytes())}
    leaf_sets = {s: {r['leaf_id'] for r in kept if r['split'] == s} for s in ('train', 'val', 'test')}
    hash_sets = {s: {r['sha256'] for r in kept if r['split'] == s} for s in ('train', 'val', 'test')}
    pix_sets = {s: {r['rgb_pixel_sha256'] for r in kept if r['split'] == s} for s in ('train', 'val', 'test')}
    checks = {}
    for a, b in (('train', 'val'), ('train', 'test'), ('val', 'test')):
        checks[f'{a}_{b}'] = {'leaf_overlap': len(leaf_sets[a] & leaf_sets[b]), 'file_hash_overlap': len(hash_sets[a] & hash_sets[b]),
                              'pixel_hash_overlap': len(pix_sets[a] & pix_sets[b])}
    summary['overlap_checks'] = checks
    summary['total_kept'] = len(kept)
    summary['seconds'] = round(time.time() - t0, 1)
    with open(out / 'manifest.jsonl', 'w') as f:
        for r in sorted(kept, key=lambda r: (r['split'], r['path'])):
            f.write(json.dumps({k: r[k] for k in ('split', 'path', 'label', 'leaf_id', 'sha256', 'rgb_pixel_sha256', 'bytes', 'width', 'height')}, ensure_ascii=False) + '\n')
    summary['manifest_sha256'] = sha((out / 'manifest.jsonl').read_bytes())
    (out / 'prepare-summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps({k: summary[k] for k in ('num_classes', 'excluded', 'overlap_checks', 'total_kept', 'seconds')}, indent=1))
    print({s: summary['splits'][s]['images'] for s in summary['splits']})


if __name__ == '__main__':
    main()
