"""Plants OS GPU-hour estimate for the 3rd Wistron Computing Power Donation Program.

Training compute per job  = k x N_params x tokens_per_epoch x epochs x runs
   k = 8 for full fine-tuning with activation recomputation (6 for fwd+bwd, +2 recompute)
   k = 6 for LoRA with recomputation (frozen base: no weight-gradient GEMMs)
GPU-seconds               = FLOPs / (H100 dense BF16 peak 989e12 x MFU)
Inference jobs are estimated from prefill FLOPs (2 x N x prompt tokens) plus decode tokens / measured-class throughput.
All figures are planning estimates; they are re-measured in the first two weeks on the donated H100 container.
"""
import json

PEAK = 989e12          # H100 SXM dense BF16 FLOP/s (NVIDIA spec sheet, without sparsity)
MFU = 0.30             # assumed model-FLOPs utilisation for VLM SFT with dynamic image resolution
EFF = PEAK * MFU

# Corpus after licence checks (images): PlantVillage grouped 40,483 (prepared) + PlantDoc 2,598 + Pl@ntNet-300K 306,146
IMAGES = 40_483 + 2_598 + 306_146
TASKS_PER_IMAGE = 2    # (a) visible-state description/identification, (b) care Q&A with product boundary + refusal
SAMPLES = IMAGES * TASKS_PER_IMAGE
TOK_PER_SAMPLE = 784 + 416   # 896x896 input -> 28x28 = 784 visual tokens (32-px merged patches) + ~416 text tokens
TOK_EPOCH = SAMPLES * TOK_PER_SAMPLE

MODELS = {'2B': 2.4e9, '4B': 4.4e9, '8B': 8.8e9, '32B': 33.5e9}  # incl. vision encoder, approximate


def train_h(model, k, epochs, runs, data_frac=1.0):
    return k * MODELS[model] * TOK_EPOCH * data_frac * epochs * runs / EFF / 3600


rows = []
def add(wp, name, hours, note):
    rows.append({'wp': wp, 'job': name, 'gpu_hours': round(hours, 1), 'note': note})

# G1 zero-shot baselines: 4 models x 3 prompt variants on val+test (40k samples), prefill-dominated + 150 decode tokens
EVAL_SAMPLES = 40_000
dec_tps = {'2B': 6000, '4B': 4500, '8B': 3000, '32B': 900}   # batched decode tokens/s per GPU (vLLM-class), to be measured
for m in MODELS:
    pre = 2 * MODELS[m] * EVAL_SAMPLES * 3 * TOK_PER_SAMPLE / EFF / 3600
    dec = EVAL_SAMPLES * 3 * 150 / dec_tps[m] / 3600
    add('G1', f'zero-shot baseline {m} x3 prompts', pre + dec, 'rule/retrieval vs VLM baseline')

# G2 teacher data generation: Qwen3-VL-235B-A22B (FP8, 4xH100), 22e9 active params, 400 output tokens per sample
pre = 2 * 22e9 * SAMPLES * TOK_PER_SAMPLE / EFF / 3600
dec = SAMPLES * 400 / (1800 / 4) / 3600            # ~1,800 tok/s aggregate on 4 GPUs -> 450 tok/s per GPU-second
add('G2', 'teacher drafts 235B-A22B FP8 on 4 GPUs', pre + dec, 'drafts are reviewed; never used as ground truth unreviewed')

# G3 main fine-tuning runs (3 seeds unless noted)
add('G3', '2B full FT, 2 ep x 3 seeds', train_h('2B', 8, 2, 3), 'deployment candidate')
add('G3', '4B full FT, 2 ep x 3 seeds', train_h('4B', 8, 2, 3), 'deployment candidate')
add('G3', '8B full FT (FSDP), 2 ep x 3 seeds', train_h('8B', 8, 2, 3), 'quality reference')
add('G3', '8B LoRA, 2 ep x 3 seeds', train_h('8B', 6, 2, 3), 'PEFT vs full comparison')
add('G3', '32B LoRA, 1 ep x 2 seeds', train_h('32B', 6, 1, 2), 'upper bound / teacher for distillation')

# G4 ablations: 8 arms (image vs text-only, +/- environment context, +/- product boundary, 448 vs 896 px) x 2 seeds, 1 epoch
add('G4', 'ablations 8B LoRA 8 arms x 2 seeds x 1 ep', train_h('8B', 6, 1, 16), 'each arm answers one hypothesis')
add('G4', 'ablations 2B full 8 arms x 2 seeds x 1 ep', train_h('2B', 8, 1, 16), 'checks transfer to deployable size')

# G5 data-scaling study (25% / 50% data) -> smallest model that meets the quality gate after the donation ends
add('G5', 'data scaling 2B/4B/8B at 25%+50%, 2 ep x 2 seeds',
    sum(train_h(m, 8, 2, 2, 0.25) + train_h(m, 8, 2, 2, 0.5) for m in ('2B', '4B', '8B')), 'portability decision')

# G6 hyper-parameter search on 10% data
add('G6', 'HP search 2B x30 trials + 8B LoRA x12 trials (10% data, 1 ep)',
    train_h('2B', 8, 1, 30, 0.1) + train_h('8B', 6, 1, 12, 0.1), 'Optuna-style early stopping')

# G7 distillation into 2B from 32B/8B teachers: teacher logits/rationales + 2 student runs
pre = 2 * MODELS['32B'] * SAMPLES * TOK_PER_SAMPLE / EFF / 3600
dec = SAMPLES * 300 / dec_tps['32B'] / 3600
add('G7', 'distillation: 32B teacher pass + 2B student 2 ep x 2', pre + dec + train_h('2B', 8, 2, 2), 'deployable student')

# G8 checkpoint evaluation (~45 checkpoints x 40k samples) + quantised-variant evaluation + load tests
ck = 45 * (2 * MODELS['8B'] * EVAL_SAMPLES * TOK_PER_SAMPLE / EFF + EVAL_SAMPLES * 150 / dec_tps['8B']) / 3600
add('G8', 'checkpoint eval x45 + INT8/INT4 variants + load tests', ck + 60, 'release gate measurements')

core = sum(r['gpu_hours'] for r in rows)
rerun = core * 0.20
total = core + rerun
out = {'assumptions': {'H100_peak_bf16_dense_flops': PEAK, 'MFU': MFU, 'images': IMAGES, 'samples': SAMPLES,
                       'tokens_per_sample': TOK_PER_SAMPLE, 'tokens_per_epoch': TOK_EPOCH},
       'jobs': rows, 'core_gpu_hours': round(core), 'rerun_reserve_20pct': round(rerun), 'total_estimate': round(total)}
# sensitivity: MFU actually achieved
for mfu in (0.35, 0.30, 0.25, 0.22, 0.20):
    out.setdefault('sensitivity_total_by_MFU', {})[str(mfu)] = round(total * MFU / mfu)
print(json.dumps(out, indent=1, ensure_ascii=False))
