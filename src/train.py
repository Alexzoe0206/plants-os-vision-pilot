"""Plants OS vision baseline trainer — single device or multi-process DDP, with checkpoint/resume and GPU-hour accounting.

Same script runs on CPU (gloo) for verification and on NVIDIA GPUs (nccl, bf16 autocast) on the donated H100 containers.

  Single process : python3 train.py --data DIR --out RUN --epochs 8
  Multi-process  : torchrun --nproc_per_node=N train.py --data DIR --out RUN --epochs 8
  Resume         : add --resume   (continues from RUN/ckpt_last.pt, bit-identical data order and augmentation)
  Simulated stop : --stop-after-steps K  (exits cleanly after K optimizer steps in this run; used for resume tests)

Every run appends a record to RUN/compute_ledger.jsonl:
  gpu_hours = devices_allocated x wall_seconds / 3600   (CPU runs are recorded with device_type=cpu and 0 GPU hours)
"""
import argparse, hashlib, json, os, random, time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--epochs', type=int, default=8)
    p.add_argument('--batch', type=int, default=128, help='global batch size')
    p.add_argument('--lr', type=float, default=2e-3)
    p.add_argument('--wd', type=float, default=5e-4)
    p.add_argument('--crop', type=int, default=80)
    p.add_argument('--width', type=int, default=32)
    p.add_argument('--seed', type=int, default=20261213)
    p.add_argument('--limit-train', type=int, default=0, help='use first N train images (for quick tests)')
    p.add_argument('--ckpt-every', type=int, default=50, help='optimizer steps between checkpoints')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--stop-after-steps', type=int, default=0)
    p.add_argument('--threads', type=int, default=0)
    p.add_argument('--simulate-crash-after-steps', type=int, default=0, help='test only: exit code 3 after K steps unless --resume')
    p.add_argument('--eval-test', action='store_true', help='evaluate the frozen test split once at the end with the best-by-val weights')
    return p.parse_args()


class Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False); self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False); self.b2 = nn.BatchNorm2d(cout)
        self.sc = None if (cin == cout and stride == 1) else nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return F.relu(y + (x if self.sc is None else self.sc(x)))


class SmallResNet(nn.Module):
    def __init__(self, n_cls, w=32):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, w, 3, 2, 1, bias=False), nn.BatchNorm2d(w), nn.ReLU())
        self.layers = nn.Sequential(Block(w, w, 1), Block(w, 2 * w, 2), Block(2 * w, 4 * w, 2), Block(4 * w, 8 * w, 2))
        self.head = nn.Linear(8 * w, n_cls)

    def forward(self, x):
        x = self.layers(self.stem(x))
        return self.head(torch.flatten(F.adaptive_avg_pool2d(x, 1), 1))


MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def to_tensor(xb_uint8, device):
    x = torch.from_numpy(xb_uint8).to(device).permute(0, 3, 1, 2).float().div_(255)
    return (x - MEAN.to(device)) / STD.to(device)


def augment(xb, gen, crop):
    """Deterministic per-batch augmentation: random crop + horizontal flip, driven by an explicit numpy Generator."""
    n, s = xb.shape[0], xb.shape[1]
    out = np.empty((n, crop, crop, 3), dtype=np.uint8)
    offs = gen.integers(0, s - crop + 1, size=(n, 2))
    flips = gen.random(n) < 0.5
    for i in range(n):
        a = xb[i, offs[i, 0]:offs[i, 0] + crop, offs[i, 1]:offs[i, 1] + crop]
        out[i] = a[:, ::-1] if flips[i] else a
    return out


def center(xb, crop):
    s = xb.shape[1]; o = (s - crop) // 2
    return np.ascontiguousarray(xb[:, o:o + crop, o:o + crop])


def macro_f1(y, p, k):
    f1s = []
    for c in range(k):
        tp = int(((p == c) & (y == c)).sum()); fp = int(((p == c) & (y != c)).sum()); fn = int(((p != c) & (y == c)).sum())
        if tp + fp + fn == 0:
            continue
        f1s.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1s))


@torch.no_grad()
def evaluate(model, X, Y, crop, device, k, bs=512):
    model.eval(); preds = []
    for i in range(0, len(X), bs):
        dt = torch.bfloat16 if (device.type == 'cuda' and torch.cuda.is_bf16_supported()) else torch.float16
        with torch.autocast(device_type=device.type, dtype=dt, enabled=device.type == 'cuda'):
            preds.append(model(to_tensor(center(X[i:i + bs], crop), device)).argmax(1).cpu().numpy())
    model.train(); p = np.concatenate(preds)
    return {'n': int(len(Y)), 'accuracy': float((p == Y).mean()), 'macro_f1': macro_f1(Y, p, k)}, p


def state_hash(model):
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def save_ckpt(path, **obj):
    tmp = str(path) + '.tmp'
    torch.save(obj, tmp); os.replace(tmp, path)  # atomic: an interrupted write never corrupts the last good checkpoint


def main():
    a = get_args()
    ddp = 'RANK' in os.environ
    if ddp:
        dist.init_process_group('nccl' if torch.cuda.is_available() else 'gloo')
        rank, world = dist.get_rank(), dist.get_world_size()
    else:
        rank, world = 0, 1
    if torch.cuda.is_available():
        local = int(os.environ.get('LOCAL_RANK', 0)); torch.cuda.set_device(local); device = torch.device('cuda', local)
    else:
        device = torch.device('cpu')
        if a.threads:
            torch.set_num_threads(a.threads)
    use_amp = device.type == 'cuda'
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp and amp_dtype == torch.float16)
    torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed)
    torch.use_deterministic_algorithms(device.type == 'cpu')
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    d = Path(a.data)
    summ = json.loads((d / 'prepare-summary.json').read_text()); k = summ['num_classes']
    Xtr, Ytr = np.load(d / 'train_x.npy', mmap_mode='r'), np.load(d / 'train_y.npy')
    Xva, Yva = np.load(d / 'val_x.npy'), np.load(d / 'val_y.npy')
    if a.limit_train:
        Xtr, Ytr = Xtr[:a.limit_train], Ytr[:a.limit_train]
    n = len(Ytr)
    assert a.batch % world == 0, 'global batch must divide world size'
    per = a.batch // world
    steps_per_epoch = n // a.batch  # drop last partial batch for identical step counts across world sizes
    total_steps = steps_per_epoch * a.epochs

    model = SmallResNet(k, a.width).to(device)
    if ddp:
        model = nn.parallel.DistributedDataParallel(model, device_ids=[device.index] if device.type == 'cuda' else None)
    core = model.module if ddp else model
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=total_steps, pct_start=0.15)
    step, best = 0, {'macro_f1': -1}
    history = []
    ck = out / 'ckpt_last.pt'
    if a.resume and ck.exists():
        s = torch.load(ck, map_location=device, weights_only=False)
        core.load_state_dict(s['model']); opt.load_state_dict(s['opt']); sched.load_state_dict(s['sched'])
        if 'scaler' in s:
            scaler.load_state_dict(s['scaler'])
        step, best, history = s['step'], s['best'], s['history']
        if rank == 0:
            print(f'[resume] from step {step} (epoch {step // steps_per_epoch}, batch {step % steps_per_epoch})', flush=True)
    t0 = time.time(); steps_this_run = 0; seen = 0
    model.train()
    while step < total_steps:
        ep, bi = divmod(step, steps_per_epoch)
        perm = np.random.default_rng([a.seed, ep]).permutation(n)
        idx = perm[bi * a.batch:(bi + 1) * a.batch][rank * per:(rank + 1) * per]
        idx_sorted = np.sort(idx)  # mmap-friendly read, order restored below
        xb = np.asarray(Xtr[idx_sorted])[np.argsort(np.argsort(idx))]
        yb = Ytr[idx]
        xb = augment(xb, np.random.default_rng([a.seed, ep, bi, rank]), a.crop)
        x = to_tensor(xb, device); y = torch.from_numpy(yb).to(device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            loss = F.cross_entropy(model(x), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        step += 1; steps_this_run += 1; seen += len(idx) * world
        end_of_epoch = step % steps_per_epoch == 0
        if end_of_epoch:
            m, _ = evaluate(core, Xva, Yva, a.crop, device, k)
            rec = {'epoch': step // steps_per_epoch, 'step': step, 'train_loss_last': float(loss.detach()), 'val': m,
                   'elapsed_s_this_run': round(time.time() - t0, 1)}
            history.append(rec)
            if rank == 0:
                print(json.dumps(rec), flush=True)
                if m['macro_f1'] > best['macro_f1']:
                    best = dict(m, epoch=rec['epoch'], step=step)
                    torch.save(core.state_dict(), out / 'best.pt')
        stop = a.stop_after_steps and steps_this_run >= a.stop_after_steps
        if rank == 0 and (step % a.ckpt_every == 0 or end_of_epoch or stop or step == total_steps):
            save_ckpt(ck, model=core.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), scaler=scaler.state_dict(), step=step, best=best,
                      history=history, args=vars(a))
        if stop:
            break
        if a.simulate_crash_after_steps and not a.resume and steps_this_run >= a.simulate_crash_after_steps:
            if rank == 0:
                print(f'[simulated crash] at step {step}', flush=True)
            os._exit(3)
    wall = time.time() - t0
    if ddp:
        dist.barrier()
    if rank == 0:
        result = {'finished': step >= total_steps, 'step': step, 'total_steps': total_steps, 'world_size': world,
                  'device_type': device.type, 'amp_dtype': str(amp_dtype) if use_amp else 'fp32', 'device_name': torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu',
                  'wall_seconds': round(wall, 2), 'images_per_second': round(seen / wall, 1) if wall else None,
                  'gpu_hours': round((world if device.type == 'cuda' else 0) * wall / 3600, 4),
                  'final_weights_sha256': state_hash(core), 'best_val': best, 'torch': torch.__version__}
        if step >= total_steps and a.eval_test and (out / 'best.pt').exists():
            core.load_state_dict(torch.load(out / 'best.pt', map_location=device))
            Xte, Yte = np.load(d / 'test_x.npy'), np.load(d / 'test_y.npy')
            m, p = evaluate(core, Xte, Yte, a.crop, device, k)
            cm = np.zeros((k, k), dtype=int)
            for t, q in zip(Yte, p):
                cm[t, q] += 1
            result['test_once_with_best_val_weights'] = m
            np.save(out / 'test_confusion.npy', cm)
        with open(out / 'compute_ledger.jsonl', 'a') as f:
            f.write(json.dumps({'run_started_unix': round(t0), **result}) + '\n')
        (out / 'last_result.json').write_text(json.dumps(result, indent=2))
        print('[result]', json.dumps(result), flush=True)
    if ddp:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
