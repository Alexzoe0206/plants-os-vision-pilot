"""Generate kaggle/plants_os_gpu_run.ipynb — the GPU verification run executed on Kaggle (free GPU, internet on)."""
import json, sys

cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})

md("""# Plants OS — GPU verification run (Kaggle)
Forever Green Biological Co., Ltd. (1% Plant Key) · https://github.com/Alexzoe0206/plants-os-vision-pilot

This notebook rebuilds the leaf-grouped PlantVillage split from public sources (pinned commit), checks it against the published
manifest, then runs the same `train.py` on GPU: (A) single GPU, (B) multi-GPU DDP with `torchrun` + NCCL, (C) automated job queue
with a simulated crash and automatic resume. Every run appends GPU-hours (= GPUs × wall seconds ÷ 3600) to a ledger, and
`nvidia-smi` is sampled every 5 s. PlantVillage data and derived results: CC BY-SA 3.0.""")

code("""import json, os, subprocess, time, sys, platform
import torch
os.makedirs('/kaggle/working/out', exist_ok=True)
print(subprocess.run(['nvidia-smi'], capture_output=True, text=True).stdout)
env = {'python': platform.python_version(), 'torch': torch.__version__, 'cuda': torch.version.cuda,
       'gpu_count': torch.cuda.device_count(),
       'gpus': [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
       'bf16_supported': torch.cuda.is_bf16_supported() if torch.cuda.is_available() else None,
       'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
json.dump(env, open('/kaggle/working/out/env.json', 'w'), indent=1); print(env)""")

code("""%%bash
set -e
cd /kaggle/working
git clone --depth 1 https://github.com/Alexzoe0206/plants-os-vision-pilot repo
git clone -q --filter=blob:none --no-checkout --sparse https://github.com/spMohanty/PlantVillage-Dataset pv
cd pv && git sparse-checkout set raw/color && git checkout -q 7f7ecc7e1eaca78107e3affe7cb5abd9427e139a
find raw/color -type f | wc -l""")

code("""%%bash
cd /kaggle/working
S=repo/data/source
python3 -I repo/src/prepare_full.py pv $S/leaf-map.json $S/color_train.txt $S/color_test.txt prepared96 96 | tail -3""")

code("""import json, gzip
def rows(lines): return {(r['split'], r['path'], r['sha256']) for r in map(json.loads, lines) if r}
mine = rows(open('/kaggle/working/prepared96/manifest.jsonl'))
pub = rows(gzip.open('/kaggle/working/repo/data/manifest.jsonl.gz', 'rt'))
summ = json.load(open('/kaggle/working/prepared96/prepare-summary.json'))
check = {'identical_split_path_filehash_rows': mine == pub, 'rows_rebuilt': len(mine), 'rows_published': len(pub),
         'splits': {k: v['images'] for k, v in summ['splits'].items()}, 'overlap_checks': summ['overlap_checks']}
json.dump(check, open('/kaggle/working/out/reproducibility_check.json', 'w'), indent=1); print(check)""")

code("""# GPU utilisation sampler (every 5 s) for the whole session
mon = subprocess.Popen('nvidia-smi --query-gpu=timestamp,index,name,utilization.gpu,memory.used,memory.total,power.draw '
                       '--format=csv -l 5 > /kaggle/working/out/gpu_util.csv', shell=True)""")

code("""%%bash
# Run A: single GPU, identical hyper-parameters to the published CPU baseline
cd /kaggle/working/repo/src
CUDA_VISIBLE_DEVICES=0 python3 train.py --data /kaggle/working/prepared96 --out /kaggle/working/out/runA_1gpu --epochs 8 --eval-test 2>&1 | grep -E '^\\{|\\[result'""")

code("""%%bash
# Run B: all visible GPUs with DDP (torchrun + NCCL)
cd /kaggle/working/repo/src
N=$(python3 -c 'import torch;print(torch.cuda.device_count())')
torchrun --standalone --nproc_per_node=$N train.py --data /kaggle/working/prepared96 --out /kaggle/working/out/runB_ddp --epochs 8 --eval-test 2>&1 | grep -E '^\\{|\\[result'""")

code("""# Run C: automated job queue on the GPUs; job 'b' crashes (exit 3) after 300 steps and must be auto-resumed
import json, os
q = '/kaggle/working/out/queue'; os.makedirs(q + '/pending', exist_ok=True)
base = ['python3', '/kaggle/working/repo/src/train.py', '--data', '/kaggle/working/prepared96', '--epochs', '3', '--ckpt-every', '100']
json.dump({'name': 'a_reference', 'gpus': 1, 'cmd': base + ['--out', '/kaggle/working/out/runC_ref']}, open(q + '/pending/a_reference.json', 'w'))
json.dump({'name': 'b_crash_resume', 'gpus': 1, 'cmd': base + ['--out', '/kaggle/working/out/runC_crash', '--simulate-crash-after-steps', '300']},
          open(q + '/pending/b_crash_resume.json', 'w'))
import torch
slots = max(1, torch.cuda.device_count())
print(subprocess.run(['python3', '/kaggle/working/repo/src/queue_runner.py', q, '--slots', str(slots), '--exit-when-empty',
                      '--gpu-log', 'queue_gpu_util.csv'], capture_output=True, text=True).stdout)""")

code("""mon.terminate()
import json, glob
def load(p):
    try: return json.load(open(p))
    except Exception: return None
A = load('/kaggle/working/out/runA_1gpu/last_result.json'); B = load('/kaggle/working/out/runB_ddp/last_result.json')
Cr = load('/kaggle/working/out/runC_ref/last_result.json'); Cc = load('/kaggle/working/out/runC_crash/last_result.json')
ledger = [json.loads(l) for l in open('/kaggle/working/out/queue/ledger.jsonl')]
cpu_ref = load('/kaggle/working/repo/results/cpu_baseline/last_result.json')
summary = {
  'env': load('/kaggle/working/out/env.json'),
  'reproducibility': load('/kaggle/working/out/reproducibility_check.json'),
  'runA_single_gpu': {k: A[k] for k in ('world_size','device_name','amp_dtype','wall_seconds','images_per_second','gpu_hours','best_val','test_once_with_best_val_weights')} if A else None,
  'runB_ddp': {k: B[k] for k in ('world_size','device_name','amp_dtype','wall_seconds','images_per_second','gpu_hours','best_val','test_once_with_best_val_weights')} if B else None,
  'runC_queue': {'ledger': ledger, 'reference_best_val': Cr and Cr['best_val'], 'crashed_then_resumed_best_val': Cc and Cc['best_val'],
                 'resumed_finished': bool(Cc and Cc['finished'])},
  'speedup_vs_cpu_images_per_second': {'cpu': cpu_ref and cpu_ref['images_per_second'],
      'single_gpu': A and A['images_per_second'], 'ddp': B and B['images_per_second']},
  'total_gpu_hours_this_session': round(sum(x['gpu_hours'] for x in (A, B) if x) + sum(r['gpu_hours_allocated'] for r in ledger), 4)}
json.dump(summary, open('/kaggle/working/out/gpu_run_summary.json', 'w'), indent=1)
print(json.dumps(summary, indent=1))""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python"}, "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True}},
      "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(sys.argv[1], 'w'), indent=1)
print('wrote', sys.argv[1])
