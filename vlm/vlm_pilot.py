"""Plants OS - vision-language model (VLM) pilot on free Kaggle GPUs.

What it measures, on the same leaf-grouped PlantVillage split as the CNN pilot (data/split_*.csv):
  1. zero-shot: an open VLM (Qwen3-VL-2B-Instruct; Qwen2.5-VL-3B-Instruct as fallback) picks 1 of 29 labels
     for a fixed, class-balanced sample of TEST images (20 per class = 580 images, seed 0).
  2. lora: a short LoRA fine-tune on a class-balanced sample of TRAIN images (40 per class = 1,160 images,
     1 epoch), then the same 580 test images are evaluated again.
  3. bench: LoRA training throughput at 896 x 896 px (the resolution assumed in the GPU-hour estimate):
     tokens/s, peak memory, achieved TFLOPS (k = 6 x params x tokens) and MFU against the GPU's fp16 peak.
Images are fetched from the authors' GitHub repository at a pinned commit and checked against the SHA-256 in
the split files. Run `python3 vlm_pilot.py all` on a machine with 2 GPUs: zero-shot runs on GPU 1 while
LoRA + benchmark run on GPU 0. Results go to --out (default /kaggle/working/out_vlm).
Licence: code MIT; PlantVillage images and derived results CC BY-SA 3.0.
"""
import argparse, csv, hashlib, io, json, math, os, random, re, subprocess, sys, time, urllib.parse, urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

RAW = 'https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/7f7ecc7e1eaca78107e3affe7cb5abd9427e139a/'
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, '..', 'data')
MODELS = ['Qwen/Qwen3-VL-2B-Instruct', 'Qwen/Qwen2.5-VL-3B-Instruct']
FP16_PEAK = {'T4': 65e12, 'P100': 18.7e12, 'A100': 312e12, 'H100': 989e12, 'L4': 121e12}


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def nice(label):
    plant, _, cond = label.partition('___')
    plant = plant.replace('_', ' ').replace(',', '').strip()
    cond = cond.replace('_', ' ').strip()
    return f'{plant} - {cond}'


def load_split(name):
    with open(os.path.join(DATA, f'split_{name}.csv'), newline='') as f:
        return list(csv.DictReader(f))


def sample(rows, per_class, seed):
    by = defaultdict(list)
    for r in rows:
        by[r['label']].append(r)
    rng = random.Random(seed)
    out = []
    for lab in sorted(by):
        rs = sorted(by[lab], key=lambda r: r['sha256'])
        rng.shuffle(rs)
        out += rs[:per_class]
    return out


def fetch(rows, cache):
    os.makedirs(cache, exist_ok=True)

    def one(r):
        dst = os.path.join(cache, r['sha256'] + '.jpg')
        if os.path.exists(dst) and hashlib.sha256(open(dst, 'rb').read()).hexdigest() == r['sha256']:
            return True
        url = RAW + urllib.parse.quote(r['path'])
        for attempt in range(4):
            try:
                b = urllib.request.urlopen(url, timeout=60).read()
                if hashlib.sha256(b).hexdigest() != r['sha256']:
                    raise ValueError('sha256 mismatch ' + r['path'])
                open(dst, 'wb').write(b)
                return True
            except Exception as e:  # noqa: BLE001
                err = e
                time.sleep(2 * (attempt + 1))
        log('download failed', r['path'], err)
        return False

    with ThreadPoolExecutor(16) as ex:
        ok = list(ex.map(one, rows))
    return [r for r, k in zip(rows, ok) if k]


def classes():
    return sorted({r['label'] for r in load_split('train')})


def prompt_text(labels):
    opts = '\n'.join(f'{i + 1}. {nice(l)}' for i, l in enumerate(labels))
    return ('This is a photo of a single plant leaf. Which option describes the plant and its condition?\n'
            f'{opts}\nAnswer with the option number only.')


def pick_model():
    import transformers
    names = MODELS if hasattr(transformers, 'Qwen3VLForConditionalGeneration') else MODELS[1:]
    return names[0]


def load(model_name, dtype_name):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    dtype = {'fp16': torch.float16, 'bf16': torch.bfloat16, 'fp32': torch.float32}[dtype_name]
    proc = AutoProcessor.from_pretrained(model_name)
    proc.tokenizer.padding_side = 'left'
    import transformers
    major, minor = (int(x) for x in transformers.__version__.split('.')[:2])
    kw = {'dtype': dtype} if (major, minor) >= (4, 56) else {'torch_dtype': dtype}
    model = AutoModelForImageTextToText.from_pretrained(model_name, attn_implementation='sdpa', device_map={'': 0}, **kw)
    assert next(model.parameters()).dtype == dtype, 'model loaded with unexpected dtype'
    return model, proc


def image(path, size):
    from PIL import Image
    im = Image.open(path).convert('RGB')
    return im.resize((size, size), Image.BICUBIC) if size and im.size != (size, size) else im


def chat(proc, ptxt, answer=None):
    msgs = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': ptxt}]}]
    if answer is None:
        return proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    msgs.append({'role': 'assistant', 'content': [{'type': 'text', 'text': answer}]})
    return proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)


def evaluate(model, proc, rows, labels, cache, size, bs, tag, out):
    import torch
    ptxt = prompt_text(labels)
    lab_idx = {l: i for i, l in enumerate(labels)}
    preds, n_vis_tok, gen_tok = [], [], 0
    model.eval()
    torch.cuda.synchronize(); t0 = time.time()
    for i in range(0, len(rows), bs):
        part = rows[i:i + bs]
        ims = [image(r.get('file') or os.path.join(cache, r['sha256'] + '.jpg'), size) for r in part]
        enc = proc(text=[chat(proc, ptxt)] * len(part), images=ims, return_tensors='pt', padding=True).to(model.device)
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=4, do_sample=False)
        new = g[:, enc['input_ids'].shape[1]:]
        gen_tok += int((new != proc.tokenizer.pad_token_id).sum())
        n_vis_tok.append(int(enc['attention_mask'].sum()) / len(part))
        for r, txt in zip(part, proc.batch_decode(new, skip_special_tokens=True)):
            m = re.search(r'\d+', txt)
            k = int(m.group()) - 1 if m else -1
            preds.append({'sha256': r['sha256'], 'label': r['label'], 'raw': txt.strip(),
                          'pred': labels[k] if 0 <= k < len(labels) else None})
        if (i // bs) % 10 == 0:
            log(tag, f'{i + len(part)}/{len(rows)}')
    torch.cuda.synchronize(); sec = time.time() - t0
    y = [lab_idx[p['label']] for p in preds]
    yh = [lab_idx[p['pred']] if p['pred'] else -1 for p in preds]
    acc = sum(a == b for a, b in zip(y, yh)) / len(y)
    f1s = []
    for c in range(len(labels)):
        tp = sum(1 for a, b in zip(y, yh) if a == c and b == c)
        fp = sum(1 for a, b in zip(y, yh) if a != c and b == c)
        fn = sum(1 for a, b in zip(y, yh) if a == c and b != c)
        f1s.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    res = {'tag': tag, 'images': len(preds), 'accuracy': round(acc, 4), 'macro_f1': round(sum(f1s) / len(f1s), 4),
           'invalid_answers': sum(1 for p in preds if p['pred'] is None), 'seconds': round(sec, 1),
           'images_per_second': round(len(preds) / sec, 3), 'avg_input_tokens_per_image': round(sum(n_vis_tok) / len(n_vis_tok), 1),
           'generated_tokens': gen_tok, 'image_px': size, 'batch_size': bs}
    with open(os.path.join(out, f'pred_{tag}.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['sha256', 'label', 'pred', 'raw']); w.writeheader(); w.writerows(preds)
    log(tag, json.dumps(res))
    return res


def encode_train(proc, ptxt, im, answer, device):
    """Tokenise one training example; loss only on the assistant answer tokens."""
    full = proc(text=[chat(proc, ptxt, answer)], images=[im], return_tensors='pt')
    prompt = proc(text=[chat(proc, ptxt)], images=[im], return_tensors='pt')
    n = prompt['input_ids'].shape[1]
    labels = full['input_ids'].clone()
    labels[:, :n] = -100
    full['labels'] = labels
    return {k: v.to(device) for k, v in full.items()}


def lora_model(model):
    import torch
    from peft import LoraConfig, get_peft_model
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads()
    cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type='CAUSAL_LM',
                     target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'])
    model = get_peft_model(model, cfg)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()   # trainable LoRA weights in fp32 so the fp16 GradScaler can unscale them
    return model


def train_steps(model, proc, examples, labels, cache, size, dtype_name, lr, accum, tag, log_every=20, max_steps=None):
    import torch
    ptxt = prompt_text(labels)
    lab_idx = {l: i for i, l in enumerate(labels)}
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    use_scaler = dtype_name == 'fp16'
    scaler = torch.amp.GradScaler('cuda', enabled=use_scaler)
    adt = {'fp16': torch.float16, 'bf16': torch.bfloat16, 'fp32': torch.float32}[dtype_name]
    total_updates = math.ceil(len(examples) / accum)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10) * max(0.0, 1 - s / max(1, total_updates)))
    model.train()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize(); t0 = time.time()
    toks, losses, nan = 0, [], 0
    for i, r in enumerate(examples):
        im = image(os.path.join(cache, r['sha256'] + '.jpg'), size)
        batch = encode_train(proc, ptxt, im, str(lab_idx[r['label']] + 1), model.device)
        toks += batch['input_ids'].numel()
        with torch.autocast('cuda', dtype=adt, enabled=dtype_name != 'fp32'):
            loss = model(**batch).loss / accum
        if not torch.isfinite(loss):
            nan += 1
            opt.zero_grad(set_to_none=True)
            if nan > 5:
                raise FloatingPointError('loss is not finite')
            continue
        scaler.scale(loss).backward()
        losses.append(float(loss) * accum)
        if (i + 1) % accum == 0 or i + 1 == len(examples):
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
        if (i + 1) % log_every == 0:
            log(tag, f'{i + 1}/{len(examples)} loss {sum(losses[-log_every:]) / max(1, len(losses[-log_every:])):.4f}')
        if max_steps and i + 1 >= max_steps:
            break
    torch.cuda.synchronize(); sec = time.time() - t0
    return {'examples': i + 1, 'seconds': round(sec, 1), 'tokens': toks, 'tokens_per_second': round(toks / sec, 1),
            'examples_per_second': round((i + 1) / sec, 3), 'peak_memory_gb': round(torch.cuda.max_memory_allocated() / 1e9, 2),
            'first_loss': round(sum(losses[:20]) / max(1, len(losses[:20])), 4) if losses else None,
            'last_loss': round(sum(losses[-20:]) / max(1, len(losses[-20:])), 4) if losses else None,
            'non_finite_skipped': nan, 'image_px': size, 'dtype': dtype_name}


def gpu_info():
    import torch
    name = torch.cuda.get_device_name(0)
    peak = next((v for k, v in FP16_PEAK.items() if k in name), None)
    return name, peak


def run_zeroshot(a):
    model_name = a.model or pick_model()
    labels = classes()
    test = fetch(sample(load_split('test'), 20, 0), a.cache)
    model, proc = load(model_name, a.dtype)
    res = evaluate(model, proc, test, labels, a.cache, a.size, a.bs, 'zeroshot', a.out)
    name, _ = gpu_info()
    res.update(model=model_name, gpu=name, dtype=a.dtype)
    json.dump(res, open(os.path.join(a.out, 'zeroshot.json'), 'w'), indent=1)


def run_lora(a):
    import torch
    model_name = a.model or pick_model()
    labels = classes()
    train = fetch(sample(load_split('train'), 40, 1), a.cache)
    test = fetch(sample(load_split('test'), 20, 0), a.cache)
    random.Random(2).shuffle(train)
    model, proc = load(model_name, a.dtype)
    nparams = sum(p.numel() for p in model.parameters())
    model = lora_model(model)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    name, peak = gpu_info()
    tr = train_steps(model, proc, train, labels, a.cache, a.size, a.dtype, 2e-4, 8, 'lora')
    ev = evaluate(model, proc, test, labels, a.cache, a.size, a.bs, 'after_lora', a.out)
    # throughput benchmark at 896 px (the resolution assumed in the application's GPU-hour estimate)
    bench_rows = train[:40]
    bench = train_steps(model, proc, bench_rows, labels, a.cache, 896, a.dtype, 1e-6, 8, 'bench896', log_every=10, max_steps=40)
    k = 6
    for d in (tr, bench):
        d['achieved_tflops_k6'] = round(k * nparams * d['tokens_per_second'] / 1e12, 2)
        d['mfu_vs_fp16_peak'] = round(k * nparams * d['tokens_per_second'] / peak, 4) if peak else None
    res = {'model': model_name, 'gpu': name, 'gpu_fp16_peak_tflops': peak and peak / 1e12, 'total_params': nparams,
           'trainable_lora_params': trainable, 'train_images': len(train), 'epochs': 1, 'lr': 2e-4, 'grad_accum': 8,
           'lora': {'r': 16, 'alpha': 32}, 'train': tr, 'after_lora_eval': ev, 'bench_896px': bench,
           'note': 'MFU uses k=6 x total params x tokens/s with gradient checkpointing and batch size 1, so it is a lower bound.'}
    json.dump(res, open(os.path.join(a.out, 'lora.json'), 'w'), indent=1)
    log('lora done', json.dumps({k: res[k] for k in ('model', 'gpu', 'total_params', 'trainable_lora_params')}))


def run_all(a):
    import torch
    os.makedirs(a.out, exist_ok=True)
    ngpu = torch.cuda.device_count()
    model_name = a.model or pick_model()
    log('gpus', ngpu, [torch.cuda.get_device_name(i) for i in range(ngpu)], 'model', model_name)
    # pre-download images once so the two workers do not race on the cache
    fetch(sample(load_split('test'), 20, 0), a.cache)
    fetch(sample(load_split('train'), 40, 1), a.cache)
    log('images ready', len(os.listdir(a.cache)))
    mon = subprocess.Popen(f'nvidia-smi --query-gpu=timestamp,index,name,utilization.gpu,memory.used,memory.total,power.draw '
                           f'--format=csv -l 5 > {a.out}/gpu_util.csv', shell=True)
    base = [sys.executable, os.path.abspath(__file__), '--out', a.out, '--cache', a.cache, '--size', str(a.size),
            '--bs', str(a.bs), '--dtype', a.dtype, '--model', model_name]
    t0 = time.time()
    procs = []
    for mode, gpu in (('lora', 0), ('zeroshot', 1 if ngpu > 1 else 0)):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
        procs.append((mode, gpu, subprocess.Popen([*base, mode], env=env,
                                                  stdout=open(f'{a.out}/{mode}.log', 'w'), stderr=subprocess.STDOUT)))
        if ngpu < 2:
            procs[-1][2].wait()
    while any(p.poll() is None for _, _, p in procs):
        time.sleep(30)
        for mode, _, _ in procs:
            tail = open(f'{a.out}/{mode}.log').read().strip().splitlines()[-1:] or ['']
            log(f'[{mode}]', tail[0][-160:])
    wall = time.time() - t0
    mon.terminate()
    rc = {mode: p.returncode for mode, _, p in procs}
    def j(n):
        try: return json.load(open(os.path.join(a.out, n)))
        except Exception: return None
    zs, lo = j('zeroshot.json'), j('lora.json')
    summary = {'model': model_name, 'return_codes': rc, 'wall_seconds_parallel': round(wall, 1),
               'gpu_hours_allocated': round(len(procs) * wall / 3600, 4) if ngpu > 1 else round(wall / 3600, 4),
               'zeroshot': zs, 'lora': lo,
               'test_images': 580, 'classes': 29, 'split': 'leaf-grouped PlantVillage (data/split_test.csv)'}
    if zs and lo:
        summary['headline'] = {'zero_shot_accuracy': zs['accuracy'], 'zero_shot_macro_f1': zs['macro_f1'],
                               'after_lora_accuracy': lo['after_lora_eval']['accuracy'], 'after_lora_macro_f1': lo['after_lora_eval']['macro_f1'],
                               'lora_train_images': lo['train_images'],
                               'bench896_tokens_per_second': lo['bench_896px']['tokens_per_second'],
                               'bench896_mfu': lo['bench_896px']['mfu_vs_fp16_peak'],
                               'bench896_peak_memory_gb': lo['bench_896px']['peak_memory_gb']}
    json.dump(summary, open(os.path.join(a.out, 'vlm_summary.json'), 'w'), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['all', 'zeroshot', 'lora'])
    ap.add_argument('--out', default='/kaggle/working/out_vlm')
    ap.add_argument('--cache', default='/kaggle/working/pv_img')
    ap.add_argument('--model', default=None)
    ap.add_argument('--dtype', default='fp16', choices=['fp16', 'bf16', 'fp32'])
    ap.add_argument('--size', type=int, default=256, help='image side in px for eval and LoRA training (PlantVillage is 256 px)')
    ap.add_argument('--bs', type=int, default=16, help='eval batch size')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    {'all': run_all, 'zeroshot': run_zeroshot, 'lora': run_lora}[a.mode](a)
