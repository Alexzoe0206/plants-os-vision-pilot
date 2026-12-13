"""Minimal automated job queue for the donated GPU container (also runs on CPU for testing).

  python3 queue_runner.py QUEUE_DIR [--slots N] [--max-retries 3] [--gpu-log gpu_util.csv]

QUEUE_DIR/pending/*.json  -> {"name": "...", "gpus": 1, "cmd": ["python3", "train.py", ...], "resume_flag": "--resume"}
Jobs are started in file-name order whenever enough GPU slots are free. If a job exits non-zero (crash, OOM, preemption),
it is re-queued with its resume flag so training continues from its last checkpoint. Finished jobs move to done/, jobs that
exhaust retries move to failed/. Every attempt is appended to QUEUE_DIR/ledger.jsonl with allocated GPUs x wall seconds,
and (when nvidia-smi exists) GPU utilisation is sampled every 60 s into the CSV given by --gpu-log.
"""
import argparse, json, os, shutil, subprocess, time
from pathlib import Path


def gpu_sample(path):
    if not shutil.which('nvidia-smi'):
        return
    q = subprocess.run(['nvidia-smi', '--query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total',
                        '--format=csv,noheader,nounits'], capture_output=True, text=True)
    with open(path, 'a') as f:
        f.write(q.stdout)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('queue'); ap.add_argument('--slots', type=int, default=4)
    ap.add_argument('--max-retries', type=int, default=3); ap.add_argument('--gpu-log', default='gpu_util.csv')
    ap.add_argument('--poll', type=float, default=2.0); ap.add_argument('--exit-when-empty', action='store_true')
    a = ap.parse_args()
    q = Path(a.queue)
    for sub in ('pending', 'running', 'done', 'failed', 'logs'):
        (q / sub).mkdir(parents=True, exist_ok=True)
    # anything left in running/ from a previous crash of the runner itself goes back to pending with resume
    for f in (q / 'running').glob('*.json'):
        j = json.loads(f.read_text()); j['resume'] = True; (q / 'pending' / f.name).write_text(json.dumps(j)); f.unlink()
    active = {}; last_sample = 0
    free = list(range(a.slots))  # GPU indices (or CPU slots) not yet assigned
    while True:
        for f in sorted((q / 'pending').glob('*.json')):
            j = json.loads(f.read_text())
            need = j.get('gpus', 1)
            if need > len(free):
                continue
            devs, free = free[:need], free[need:]
            cmd = list(j['cmd']) + ([j.get('resume_flag', '--resume')] if j.get('resume') else [])
            env = dict(os.environ)
            env['CUDA_VISIBLE_DEVICES'] = ','.join(str(d) for d in devs)
            log = open(q / 'logs' / f'{f.stem}.log', 'a')
            p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
            (q / 'running' / f.name).write_text(json.dumps(j)); f.unlink()
            active[p.pid] = (j, p, time.time(), devs)
            print(f'[start] {f.stem} pid={p.pid} devices={devs} resume={bool(j.get("resume"))}', flush=True)
        for pid, (j, p, t0, devs) in list(active.items()):
            rc = p.poll()
            if rc is None:
                continue
            free = sorted(free + devs)
            wall = time.time() - t0; name = j['name']
            rec = {'job': name, 'returncode': rc, 'gpus_allocated': j.get('gpus', 1), 'wall_seconds': round(wall, 1),
                   'gpu_hours_allocated': round(j.get('gpus', 1) * wall / 3600, 4), 'devices': devs, 'attempt': j.get('attempt', 1),
                   'resumed': bool(j.get('resume')), 'ended_unix': round(time.time())}
            with open(q / 'ledger.jsonl', 'a') as lf:
                lf.write(json.dumps(rec) + '\n')
            src = q / 'running' / f'{name}.json'
            if rc == 0:
                shutil.move(src, q / 'done' / f'{name}.json')
                print(f'[done] {name} {wall:.1f}s', flush=True)
            elif j.get('attempt', 1) <= a.max_retries:
                j['attempt'] = j.get('attempt', 1) + 1; j['resume'] = True
                (q / 'pending' / f'{name}.json').write_text(json.dumps(j)); src.unlink()
                print(f'[requeue] {name} rc={rc} -> attempt {j["attempt"]} with resume', flush=True)
            else:
                shutil.move(src, q / 'failed' / f'{name}.json')
                print(f'[failed] {name} rc={rc}', flush=True)
            del active[pid]
        if time.time() - last_sample > 60:
            gpu_sample(q / a.gpu_log); last_sample = time.time()
        if a.exit_when_empty and not active and not any((q / 'pending').glob('*.json')):
            break
        time.sleep(a.poll)


if __name__ == '__main__':
    main()
