# Plants OS — Vision Pilot

Open research tooling from **Forever Green Biological Co., Ltd.** (永綠生物科技股份有限公司, brand **1% Plant Key / 1% 植物關鍵**, Kaohsiung, Taiwan) for Plants OS, our product-grounded plant-care AI.

This repository publishes what we have actually built and measured so far:

| Component | What it is | Status |
|---|---|---|
| `data/` | Leaf-grouped train / val / test split of the PlantVillage color set (40,483 images, 29 classes) with per-file SHA-256 | Released |
| `src/prepare_full.py` | Rebuilds the split from the authors' pinned sources; drops images whose leaf ID cannot be uniquely confirmed; removes content duplicates; verifies zero leakage | Released |
| `src/train.py` | Trainer for 1 device or multi-process DDP (`torchrun`, gloo/NCCL); atomic checkpoint + bit-exact resume; BF16/FP16 AMP on GPU; GPU-hour ledger | Released |
| `src/queue_runner.py` | Automated job queue: assigns GPUs, re-queues crashed jobs with `--resume`, logs GPU-hours and `nvidia-smi` utilisation | Released |
| `src/gpu_estimate.py` | Reproducible GPU-hour estimate for the planned vision-language-model work | Released |
| `kaggle/plants_os_gpu_run.ipynb` | GPU verification run (single GPU, multi-GPU DDP, queue crash/resume) | See *GPU run* below |

## Data split

Source: PlantVillage, authors' GitHub `spMohanty/PlantVillage-Dataset` at commit `7f7ecc7e1eaca78107e3affe7cb5abd9427e139a` (54,305 color images) and the authors' train/test lists and leaf map from Hugging Face `mohanty/PlantVillage` revision `9e97599868962bd0079b8db4b7f1efa9185fa1e7` (copied to `data/source/`).

| Split | Images | Leaf groups |
|---|---:|---:|
| train | 29,253 | 5,460 |
| val | 3,345 | 606 |
| test (authors' test list only) | 7,885 | 1,456 |

Excluded: 10,993 train / 2,822 test images without a uniquely confirmed leaf ID (no fallback IDs), 7 exact or decoded-pixel duplicates. Leaf-ID, file-hash and pixel-hash overlap between every pair of splits is **0**. Validation = ~10 % of training leaf groups per class, chosen by seeded SHA-256 order. Full manifest: `data/manifest.jsonl.gz`; CSV lists: `data/split_*.csv`.

```bash
git clone -q --filter=blob:none --no-checkout --sparse https://github.com/spMohanty/PlantVillage-Dataset pv
cd pv && git sparse-checkout set raw/color && git checkout -q 7f7ecc7e1eaca78107e3affe7cb5abd9427e139a && cd ..
python3 -I src/prepare_full.py pv data/source/leaf-map.json data/source/color_train.txt data/source/color_test.txt prepared96 96
```

## Results so far (CPU)

Small ResNet (1,233,853 parameters), 80 px random crop + flip, AdamW + OneCycle, batch 128, 8 epochs, seed 20261213, 2 CPU cores.
Best weights chosen on validation; the frozen test split evaluated once.

| | Accuracy | Macro-F1 |
|---|---:|---:|
| Validation (epoch 8) | 98.54 % | 0.9753 |
| **Test (7,885 images, once)** | **98.80 %** | **0.9838** |

Throughput 268.6 img/s on 2 CPU cores (14.5 min). PlantVillage is lab imagery; these numbers do not transfer to home or florist photos, which Plants OS evaluates separately.

Fault tolerance (`results/fault_tolerance/`): an interrupted-then-resumed run, a 2-process DDP run interrupted and resumed, and a queue job that crashes (exit 3) and is automatically re-queued all finish with final weights **bit-identical** to the uninterrupted run (CPU, deterministic algorithms).

## GPU run (Kaggle, 2 × NVIDIA Tesla T4, 2026-12-13)

Public notebook with outputs: https://www.kaggle.com/code/forevergreenbio/plants-os-gpu-verification-run · numbers: `results/gpu/gpu_run_summary.json`

The notebook re-downloaded the 54,305 source images at the pinned commit, rebuilt the split with `src/prepare_full.py` and matched `data/manifest.jsonl.gz` row-for-row (split + path + file SHA-256: 40,483 / 40,483 identical). Same trainer and hyper-parameters as the CPU baseline, 8 epochs, test split evaluated once:

| Run | Devices | Wall time | Images/s | GPU-hours | Test accuracy | Test macro-F1 |
|---|---|---:|---:|---:|---:|---:|
| CPU baseline | 2 CPU cores | 14.5 min | 269 | 0 | 98.80 % | 0.9838 |
| A — single GPU | 1 × T4 | 6.9 min | 566 | 0.1145 | 98.64 % | 0.9816 |
| B — DDP (`torchrun`, NCCL) | 2 × T4 | 3.6 min | 1,073 | 0.1209 | 98.74 % | 0.9824 |

DDP gives 1.89× the single-GPU throughput. Run C: the job queue placed two jobs on GPU 0 and GPU 1; the job on GPU 1 crashed on purpose at step 300 (exit 3), was re-queued automatically with `--resume`, and finished with the same validation result as the uninterrupted reference (accuracy 0.9617, macro-F1 0.9425). `nvidia-smi` sampled every 5 s: GPU 0 mean utilisation 82.5 %, GPU 1 39.0 % (GPU 1 is idle during single-GPU runs). Whole session: 0.326 GPU-hours in the ledger.

For this small CNN the bottleneck on T4 is CPU-side augmentation, not GPU compute; the vision-language-model work moves augmentation to the GPU and uses multi-worker loading.

## Vision-language model pilot (Kaggle, 2 × Tesla T4, 2026-12-13)

`vlm/vlm_pilot.py all` runs two jobs in parallel, one per GPU, on the same leaf-grouped split (29 classes):

| | Accuracy | Macro-F1 | Notes |
|---|---|---|---|
| Qwen3-VL-2B-Instruct, zero-shot | 12.4% | 0.098 | 580 test images (20 per class), multiple choice, 0 unparsable answers |
| same model after LoRA (r=16), 1 epoch on 1,160 train images | **72.8%** | **0.715** | 10.7 min on one T4, FP16, loss 1.37 → 0.30 |

Throughput check at 896 × 896 px (the resolution used in the GPU-hour estimate): **1,093 tokens per training sample**
(estimate assumes 1,200), 578 tokens/s, 6.7 GB peak memory, MFU 11% of T4 FP16 peak with batch size 1 and gradient
checkpointing (a lower bound, not transferable to H100). Total 0.48 GPU-hours.
Public notebook with outputs: https://www.kaggle.com/code/forevergreenbio/plants-os-vlm-pilot-qwen3-vl-zero-shot-vs-lora ·
raw numbers: `results/vlm/vlm_summary.json`. PlantVillage is a controlled-lab dataset; these numbers show the method works,
not field performance.

## Continuous integration and container image

Every push runs `tests/check_repo.py` (split files identical to the manifest, 29 classes, no leaf or file overlap between
splits, GPU-hour estimate reproduces, all scripts compile) and, on `main`, builds and pushes a CUDA image:

```
docker pull ghcr.io/alexzoe0206/plants-os-vision-pilot:latest
docker run --gpus all --rm ghcr.io/alexzoe0206/plants-os-vision-pilot:latest python3 vlm/vlm_pilot.py all --out /out --cache /cache
```

## Public boundary test set (generic, v0)

`data/boundary_tests_public_v0.jsonl`: 16 generic plant-care questions (Traditional Chinese) where a care assistant must
escalate, refuse, avoid guarantees, or ask for better photos instead of recommending a product (categories: safety
escalation, misuse, mixing, no guarantee, unlisted dosage, uncertainty, triage before product, wrong product, out of
scope). The company's product-specific boundary set (40 items, built from its own catalogue) stays private.

## Planned work

Plants OS will compare rule/retrieval baselines with Qwen3-VL 2B–32B, fine-tune where it helps (full and LoRA), run ablations, distil to a deployable 2B–4B model and quantise it. `src/gpu_estimate.py` gives the GPU-hour budget: 3,566 GPU-hours at 30 % MFU, 4,863 at 22 %.

## Licences

- Code (`src/`, `kaggle/`): MIT — see `LICENSE`.
- Data split, manifest and anything trained on PlantVillage (`data/`, `results/`, including `best.pt`): CC BY-SA 3.0, following the PlantVillage licence — see `DATA_LICENSE.md`.

Hughes, D. P. & Salathé, M. (2015). *An open access repository of images on plant health to enable the development of mobile disease diagnostics.* arXiv:1511.08060.

---

**中文摘要**：永綠生物科技（1% 植物關鍵）Plants OS 公開的研究工具。內容包含 PlantVillage 葉片群組分割（40,483 張，三組之間零洩漏），可中斷續跑、可多卡分散式的訓練程式，自動工作佇列，以及 GPU 小時估算。CPU 基準的凍結測試結果為 Accuracy 98.80%、Macro-F1 0.9838。在 Kaggle 2 張 Tesla T4 上實跑：單卡測試 Accuracy 98.64%，雙卡 DDP 98.74%，吞吐為單卡的 1.89 倍；排程器在 GPU 上模擬當機後自動續跑完成。程式採 MIT 授權；資料與以 PlantVillage 訓練的成果採 CC BY-SA 3.0。本專案程式在 AI 協助下開發，所有數字皆由 `results/` 內的結果檔產生。
