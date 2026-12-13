"""Plants OS - data-scaling and lab-to-field check for the VLM pilot (free Kaggle GPUs, 2 x T4).

Two workers run in parallel, one per GPU, with the same model, prompt and hyper-parameters as vlm_pilot.py:
  GPU 0: LoRA on 160 train images per class (1 epoch), then evaluate.
  GPU 1: zero-shot on field photos, then LoRA on 40 train images per class (1 epoch), then evaluate.
Each LoRA model is evaluated on
  (a) the same 580 frozen PlantVillage test images used by vlm_pilot.py (lab photos, leaf-grouped split), and
  (b) field photos from PlantDoc (Singh et al., 2020; github.com/pratikkayal/PlantDoc-Dataset), for the PlantDoc
      folders that correspond to one of the 29 classes. PlantDoc is never used for training.
Run:  python3 vlm_scale.py all     (results in --out, default /kaggle/working/out_scale)
"""
import argparse, hashlib, json, os, random, subprocess, sys, time
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vlm_pilot as vp  # noqa: E402

PLANTDOC_URL = 'https://github.com/pratikkayal/PlantDoc-Dataset'
# PlantDoc folder name (lower-case) -> PlantVillage label used in our 29-class split
PD_MAP = {
    'apple scab leaf': 'Apple___Apple_scab',
    'apple leaf': 'Apple___healthy',
    'apple rust leaf': 'Apple___Cedar_apple_rust',
    'bell_pepper leaf spot': 'Pepper,_bell___Bacterial_spot',
    'bell_pepper leaf': 'Pepper,_bell___healthy',
    'blueberry leaf': 'Blueberry___healthy',
    'cherry leaf': 'Cherry_(including_sour)___healthy',
    'peach leaf': 'Peach___healthy',
    'potato leaf early blight': 'Potato___Early_blight',
    'potato leaf late blight': 'Potato___Late_blight',
    'raspberry leaf': 'Raspberry___healthy',
    'soyabean leaf': 'Soybean___healthy',
    'soybean leaf': 'Soybean___healthy',
    'strawberry leaf': 'Strawberry___healthy',
    'tomato early blight leaf': 'Tomato___Early_blight',
    'tomato septoria leaf spot': 'Tomato___Septoria_leaf_spot',
    'tomato leaf bacterial spot': 'Tomato___Bacterial_spot',
    'tomato leaf late blight': 'Tomato___Late_blight',
    'tomato leaf yellow virus': 'Tomato___Tomato_Yellow_Leaf_Curl_Virus',
    'tomato leaf': 'Tomato___healthy',
    'tomato mold leaf': 'Tomato___Leaf_Mold',
    'tomato two spotted spider mites leaf': 'Tomato___Spider_mites Two-spotted_spider_mite',
    'grape leaf black rot': 'Grape___Black_rot',
}


def plantdoc_rows(root, per_class, seed=0):
    from PIL import Image
    labels = set(vp.classes())
    by, unmapped = defaultdict(list), Counter()
    for split in ('train', 'test'):
        d = os.path.join(root, split)
        if not os.path.isdir(d):
            continue
        for folder in sorted(os.listdir(d)):
            lab = PD_MAP.get(folder.strip().lower())
            files = [f for f in sorted(os.listdir(os.path.join(d, folder))) if not f.startswith('.')]
            if not lab or lab not in labels:
                unmapped[folder] += len(files)
                continue
            for f in files:
                by[lab].append(os.path.join(d, folder, f))
    rng = random.Random(seed)
    rows, bad = [], 0
    for lab in sorted(by):
        paths = sorted(by[lab]); rng.shuffle(paths)
        taken = 0
        for p in paths:
            if taken >= per_class:
                break
            try:
                with Image.open(p) as im:
                    im.convert('RGB').load()
            except Exception:  # noqa: BLE001
                bad += 1
                continue
            rows.append({'file': p, 'label': lab, 'sha256': hashlib.sha256(open(p, 'rb').read()).hexdigest()})
            taken += 1
    info = {'classes_mapped': len(by), 'images_used': len(rows), 'unreadable_skipped': bad,
            'per_class_cap': per_class, 'per_class_used': dict(Counter(r['label'] for r in rows)),
            'folders_not_in_29_classes': dict(unmapped)}
    return rows, info


def worker(a):
    import torch
    os.makedirs(a.out, exist_ok=True)
    labels = vp.classes()
    test = vp.fetch(vp.sample(vp.load_split('test'), 20, 0), a.cache)
    field, finfo = plantdoc_rows(a.plantdoc, a.field_cap)
    train = vp.fetch(vp.sample(vp.load_split('train'), a.per_class, 1), a.cache)
    random.Random(2).shuffle(train)
    model, proc = vp.load(a.model, a.dtype)
    res = {'model': a.model, 'gpu': torch.cuda.get_device_name(0), 'per_class': a.per_class, 'train_images': len(train),
           'field_set': finfo}
    if a.zeroshot_field:
        res['zeroshot_field'] = vp.evaluate(model, proc, field, labels, a.cache, a.size, a.bs, 'zeroshot_field', a.out)
    model = vp.lora_model(model)
    res['train'] = vp.train_steps(model, proc, train, labels, a.cache, a.size, a.dtype, 2e-4, 8, f'lora{a.per_class}', log_every=40)
    res['lab_test'] = vp.evaluate(model, proc, test, labels, a.cache, a.size, a.bs, f'lora{a.per_class}_lab', a.out)
    res['field_test'] = vp.evaluate(model, proc, field, labels, a.cache, a.size, a.bs, f'lora{a.per_class}_field', a.out)
    model.save_pretrained(os.path.join(a.out, f'adapter_lora{a.per_class}'))
    json.dump(res, open(os.path.join(a.out, f'scale_{a.per_class}.json'), 'w'), indent=1)
    vp.log('done', a.per_class)


def run_all(a):
    import torch
    os.makedirs(a.out, exist_ok=True)
    if not os.path.isdir(a.plantdoc):
        subprocess.run(['git', 'clone', '-q', '--depth', '1', PLANTDOC_URL, a.plantdoc], check=True)
    head = subprocess.run(['git', '-C', a.plantdoc, 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    lic = ''
    for n in ('LICENSE', 'LICENSE.md', 'LICENSE.txt', 'README.md'):
        p = os.path.join(a.plantdoc, n)
        if os.path.exists(p):
            lic += f'--- {n} (first 400 chars)\n' + open(p, errors='ignore').read()[:400] + '\n'
    print(lic, flush=True)
    _, finfo = plantdoc_rows(a.plantdoc, a.field_cap)
    vp.log('plantdoc commit', head, json.dumps(finfo, ensure_ascii=False))
    vp.fetch(vp.sample(vp.load_split('test'), 20, 0), a.cache)
    vp.fetch(vp.sample(vp.load_split('train'), 160, 1), a.cache)
    model = a.model or vp.pick_model()
    ngpu = torch.cuda.device_count()
    mon = subprocess.Popen(f'nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 10 > {a.out}/gpu_util.csv', shell=True)
    base = [sys.executable, os.path.abspath(__file__), 'worker', '--out', a.out, '--cache', a.cache, '--plantdoc', a.plantdoc,
            '--model', model, '--dtype', a.dtype, '--size', str(a.size), '--bs', str(a.bs), '--field-cap', str(a.field_cap)]
    jobs = [(0, ['--per-class', '160']), (1 if ngpu > 1 else 0, ['--per-class', '40', '--zeroshot-field'])]
    t0, procs = time.time(), []
    for gpu, extra in jobs:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
        tag = extra[1]
        procs.append((tag, subprocess.Popen(base + extra, env=env, stdout=open(f'{a.out}/worker{tag}.log', 'w'), stderr=subprocess.STDOUT)))
        if ngpu < 2:
            procs[-1][1].wait()
    while any(p.poll() is None for _, p in procs):
        time.sleep(60)
        for tag, _ in procs:
            lines = open(f'{a.out}/worker{tag}.log').read().strip().splitlines()
            vp.log(f'[{tag}]', (lines[-1] if lines else '')[-150:])
    mon.terminate()
    wall = time.time() - t0
    out = {'plantdoc_commit': head, 'wall_seconds_parallel': round(wall, 1),
           'gpu_hours_allocated': round(wall * (2 if ngpu > 1 else 1) / 3600, 3),
           'return_codes': {tag: p.returncode for tag, p in procs}}
    for tag, _ in procs:
        try:
            out[f'lora{tag}'] = json.load(open(os.path.join(a.out, f'scale_{tag}.json')))
        except Exception as e:  # noqa: BLE001
            out[f'lora{tag}'] = {'error': repr(e)}
    json.dump(out, open(os.path.join(a.out, 'scale_summary.json'), 'w'), indent=1)
    short = {k: v for k, v in out.items() if not k.startswith('lora')}
    for tag in ('40', '160'):
        r = out.get(f'lora{tag}', {})
        short[f'lora{tag}'] = {'train_images': r.get('train_images'), 'train_min': round(r.get('train', {}).get('seconds', 0) / 60, 1),
                               'lab_acc': r.get('lab_test', {}).get('accuracy'), 'lab_f1': r.get('lab_test', {}).get('macro_f1'),
                               'field_acc': r.get('field_test', {}).get('accuracy'), 'field_f1': r.get('field_test', {}).get('macro_f1'),
                               'zeroshot_field_acc': r.get('zeroshot_field', {}).get('accuracy'),
                               'zeroshot_field_f1': r.get('zeroshot_field', {}).get('macro_f1'),
                               'field_images': r.get('field_set', {}).get('images_used'),
                               'field_classes': r.get('field_set', {}).get('classes_mapped')}
    print('SUMMARY ' + json.dumps(short, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['all', 'worker'])
    ap.add_argument('--out', default='/kaggle/working/out_scale')
    ap.add_argument('--cache', default='/kaggle/working/pv_img')
    ap.add_argument('--plantdoc', default='/kaggle/working/PlantDoc-Dataset')
    ap.add_argument('--model', default=None)
    ap.add_argument('--dtype', default='fp16')
    ap.add_argument('--size', type=int, default=256)
    ap.add_argument('--bs', type=int, default=16)
    ap.add_argument('--per-class', type=int, default=40)
    ap.add_argument('--field-cap', type=int, default=40)
    ap.add_argument('--zeroshot-field', action='store_true')
    a = ap.parse_args()
    {'all': run_all, 'worker': worker}[a.mode](a)
