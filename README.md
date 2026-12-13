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

## GPU run

`kaggle/plants_os_gpu_run.ipynb` rebuilds the split from public sources, checks it row-by-row against `data/manifest.jsonl.gz`, and runs the same trainer on GPU (single GPU, all GPUs with DDP, and the queue crash/resume test), sampling `nvidia-smi` every 5 s. Results are added to `results/gpu/` when the run completes.

## Planned work

Plants OS will compare rule/retrieval baselines with Qwen3-VL 2B–32B, fine-tune where it helps (full and LoRA), run ablations, distil to a deployable 2B–4B model and quantise it. `src/gpu_estimate.py` gives the GPU-hour budget: 3,566 GPU-hours at 30 % MFU, 4,863 at 22 %.

## Licences

- Code (`src/`, `kaggle/`): MIT — see `LICENSE`.
- Data split, manifest and anything trained on PlantVillage (`data/`, `results/`, including `best.pt`): CC BY-SA 3.0, following the PlantVillage licence — see `DATA_LICENSE.md`.

Hughes, D. P. & Salathé, M. (2015). *An open access repository of images on plant health to enable the development of mobile disease diagnostics.* arXiv:1511.08060.

---

**中文摘要**：永綠生物科技（1% 植物關鍵）Plants OS 公開的研究工具。內容包含 PlantVillage 葉片群組分割（40,483 張，三組之間零洩漏），可中斷續跑、可多卡分散式的訓練程式，自動工作佇列，以及 GPU 小時估算。CPU 基準的凍結測試結果為 Accuracy 98.80%、Macro-F1 0.9838。GPU 實跑結果會更新到 `results/gpu/`。程式採 MIT 授權；資料與以 PlantVillage 訓練的成果採 CC BY-SA 3.0。本專案程式在 AI 協助下開發，所有數字皆由 `results/` 內的結果檔產生。
