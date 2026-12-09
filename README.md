# Jersey logo pipeline

End-to-end system for soccer broadcast video: find logos on players, name the brand, and score how strongly each brand appears.

**Default path (what you usually run):**

```
match video
  → player YOLO          (where are the players?)
  → 1-class logo YOLO    (where are logos? class = "logo" only)
  → containment filter   (keep logos that sit on a player)
  → logo_classifier      (ResNet-50 brand ID on each crop)
  → presence scores      (per hit + per brand aggregates)
  → annotated MP4 + charts/CSVs
```

There is also an **alternate one-shot path**: a single multi-class YOLO that both localizes and names the brand (no ResNet). That is useful for experiments; the presence pipeline above is the main product path.

Branch intended for use: **`final`**.

## Dataset inputs by Colab notebook (quick reference)

[![Dataset & Roboflow Tracking Sheet](https://img.shields.io/badge/Open-Dataset%20%26%20Roboflow%20Tracking%20Sheet-34A853?style=for-the-badge&logo=google-sheets&logoColor=white)](https://docs.google.com/spreadsheets/d/1aFTflmiIrB43JPFam8_wSHL7xt5BLDmXt1YirBrDbgg/edit?usp=sharing)

This sheet is the canonical record of dataset construction and Roboflow exports used across runs.

| Notebook | Primary dataset input(s) |
|----------|---------------------------|
| `notebooks/Logo_Detector_Train_Colab.ipynb` | Roboflow YOLOv8 `.zip` logo datasets uploaded in Colab (merged + remapped to single class `logo`), including the 9-match baseline and optional larger football-logo sets |
| `notebooks/Logo_Classifier_Train_Colab.ipynb` | Brand logo classification image dataset (full class vocabulary) for ResNet training; exported as classifier-ready train/val structure from the data build workflow |
| `notebooks/Player_Detector_Train_Colab.ipynb` | Roboflow `soccer-iqjx5` v2 player dataset (YOLOv8 format) |
| `notebooks/OneShot_MultiClass_Detector_Colab.ipynb` | Multi-class Roboflow YOLOv8 `.zip` datasets that keep brand class names (no collapse to `logo`) |
| `notebooks/OWL_Match_Labeler_Colab.ipynb` | Match frames/images + text prompts for OWLv2 few-shot labeling; outputs YOLO-format labels/exports that feed detector dataset zips |

---

## Table of contents

1. [How it works](#how-it-works)
2. [Repository layout](#repository-layout)
3. [What the empty folders are for](#what-the-empty-folders-are-for)
4. [Setup](#setup)
5. [Run the pipeline (inference)](#run-the-pipeline-inference)
6. [Weights](#weights)
7. [Results gallery](#results-gallery)
8. [Training (Colab notebooks)](#training-colab-notebooks)
9. [Alternate: one-shot multi-class YOLO](#alternate-one-shot-multi-class-yolo)
10. [Match-brand restriction (Wikipedia)](#match-brand-restriction-wikipedia)
11. [Presence score](#presence-score)
12. [Outputs explained](#outputs-explained)
13. [Scripts reference](#scripts-reference)
14. [Git / LFS notes](#git--lfs-notes)

---

## How it works

### 1. Player detection

`weights/player_detector.pt` is a YOLOv8 model trained to find players (Roboflow `soccer-iqjx5` v2). Logos that are not associated with a player (ads on boards, crowd merch, UI overlays) are discarded later.

### 2. Logo localization (1-class)

`weights/logo_detector.pt` is a **class-agnostic** YOLOv8 detector: every positive is simply `logo`. Brand identity is *not* decided here. That keeps localization stable when brand vocabularies fight each other across datasets.

### 3. Containment + filters

For each logo box the pipeline checks that enough of it overlaps an (optionally padded) player box (`--contain-thr`, default `0.40`). Extra filters:

| Flag | Role |
|------|------|
| `--logo-conf` | Drop weak logo detections (default `0.45`) |
| `--max-box-area` | Drop huge boxes that are usually wrong (default `0.25` of frame) |
| `--skip-wide` | Drop frames that look like wide grass shots (`--green-ratio-wide`) |
| `--cls-conf-min` | Drop weak classifier top-1 scores (default `0.12`) |

### 4. Brand classification

Each kept crop is resized to 224×224 and classified with `weights/logo_classifier.pth` (ResNet-50, large brand vocabulary, temperature scaling, special `unknown` / other-class handling).

Optional: restrict softmax to Wikipedia kit/sponsor brands for the two clubs in the match (`--clubs` + `--match-season`). That is an **inference prior only** — training still uses the full vocabulary.

### 5. Presence

Each accepted hit gets a presence score (see [Presence score](#presence-score)). Brands are aggregated into averages, charts, and CSVs under `outputs/`.

---

## Repository layout

```
csc490-group2/
├── README.md                 ← this file
├── run_pipeline.sh           ← one-command wrapper for the full presence pipeline
├── .gitignore                ← ignores local media, zips, venv, Ultralytics runs
├── .gitattributes            ← Git LFS for *.pth
│
├── scripts/                  ← all local Python entrypoints
│   ├── render_detect_classify_presence.py   # main pipeline
│   ├── match_brands.py                      # Wikipedia → match brand list
│   └── train_and_render_brand_logos.py      # alternate multi-class YOLO train/video
│
├── notebooks/                ← Google Colab trainers / labelers
│   ├── Logo_Detector_Train_Colab.ipynb
│   ├── Logo_Classifier_Train_Colab.ipynb
│   ├── Player_Detector_Train_Colab.ipynb
│   ├── OneShot_MultiClass_Detector_Colab.ipynb
│   └── OWL_Match_Labeler_Colab.ipynb
│
├── weights/                  ← model checkpoints (tracked; see weights/README.md)
│   ├── logo_detector.pt
│   ├── player_detector.pt
│   ├── logo_classifier.pth
│   └── README.md
│
├── results/                  ← tracked training / eval figures (see Results gallery)
│   ├── custom-pipeline/      # 1-class detector (+ classifier placeholder)
│   └── one-shot-detector-classifier/
│
├── videos/                   ← put match MP4s here (contents gitignored)
│   └── .gitkeep
├── datasets/                 ← Roboflow YOLO zips (see datasets/README.md; zips gitignored)
│   ├── README.md
│   ├── custom-matches/       # our match-labeled Roboflow exports
│   └── pre-existing-logos/   # third-party / public logo Roboflow projects
└── outputs/                  ← rendered videos, charts, CSVs, Ultralytics runs (gitignored)
    └── .gitkeep
```

Local-only (not part of the “product” tree; ignored by git):

| Path | Purpose |
|------|---------|
| `.venv/` | Optional local Python virtualenv |
| `.idea/` | JetBrains/IDE project files |
| `runs/` | Ultralytics default run dir if created at repo root |

---

## What the empty folders are for

These directories ship with only a `.gitkeep` so Git keeps the folder. Their *contents* are ignored (large / regenerable), so a fresh clone looks “empty” until you add files:

| Folder | You put here | Produced by |
|--------|--------------|-------------|
| **`videos/`** | Match broadcast MP4s (e.g. `athletico_real_2023.mp4`) | You / data collection |
| **`datasets/`** | Roboflow YOLOv8 `.zip` exports (`custom-matches/` + `pre-existing-logos/`); see [`datasets/README.md`](datasets/README.md) | Roboflow / OWL export |
| **`outputs/`** | Pipeline renders, presence charts/CSVs, optional Ultralytics train runs | `run_pipeline.sh`, scripts, local YOLO train |
| **`results/custom-pipeline/classifier/`** | Placeholder for logo_classifier training charts (empty for now) | `Logo_Classifier_Train_Colab.ipynb` |

`run_pipeline.sh` requires `--video videos/<match>.mp4` (or a single MP4 already in `videos/`). Output goes to `outputs/<video_stem>_pipeline_presence/` — nothing is hard-coded to a specific club.

---

## Setup

### Requirements

- Python 3.10+ recommended
- macOS / Linux (CUDA GPU optional; MPS / CPU also work, slower)
- Network access if using `--clubs` (Wikipedia scrape)

### Install

```bash
cd csc490-group2
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install torch torchvision ultralytics opencv-python pillow numpy pandas pyyaml requests
```

`run_pipeline.sh` prefers `.venv/bin/python` when present, otherwise `python3` on your PATH.

### Clone notes

- Checkout branch **`final`**.
- `logo_classifier.pth` is stored with **Git LFS** (see `.gitattributes`). After clone: `git lfs pull` if the `.pth` looks tiny / pointer-only.
- YOLO `.pt` weights in `weights/` are normal Git blobs in this repo; dataset zips and videos are not.

---

## Run the pipeline (inference)

### Quick start

```bash
# 1. Put a match video in videos/
cp /path/to/some_match.mp4 videos/

# 2. Run (defaults: weights above, minutes 0–30, out-dir from video stem)
./run_pipeline.sh --video videos/some_match.mp4
```

Artifacts land in `outputs/some_match_pipeline_presence/`.

### With match-brand restriction

```bash
./run_pipeline.sh --video videos/athletico_real_2023.mp4 \
  --clubs "Atlético Madrid" "Real Madrid CF" --match-season 2023-24
```

`--clubs` names must match **English Wikipedia page titles**. `--extra-brands` forces brands that wiki tables miss (broadcast overlays, etc.).

### Call the Python script directly

```bash
python scripts/render_detect_classify_presence.py \
  --video videos/some_match.mp4 \
  --logo-weights weights/logo_detector_9_datasets.pt \
  --player-weights weights/player_detector.pt \
  --logo-classifier-weights weights/logo_classifier_final.pth \
  --out-dir outputs/some_match_pipeline_presence \
  --start-minute 0 --end-minute 30 \
  --logo-conf 0.45 --max-box-area 0.25 --skip-wide
```

Useful knobs (all optional unless noted):

| Flag | Default | Meaning |
|------|---------|---------|
| `--start-minute` / `--end-minute` | `0` / `10` | Clip window |
| `--logo-conf` | `0.45` | Logo YOLO confidence |
| `--player-conf` | `0.25` | Player YOLO confidence |
| `--contain-thr` | `0.40` | Min logo∩player overlap ratio |
| `--cls-conf-min` | `0.12` | Min classifier top-1 |
| `--max-box-area` | `0.25` | Max logo box area as fraction of frame |
| `--skip-wide` | off | Enable wide-shot grass filter |
| `--device` | auto | `cuda:0` / `mps` / `cpu` |
| `--manual-brands` | — | Skip wiki; use this exact brand list |

---

## Weights

Documented in detail in [`weights/README.md`](weights/README.md). Summary:

| File | Role | Used by default pipeline? |
|------|------|---------------------------|
| `weights/logo_detector.pt` | 1-class logo YOLO (`nc=1`, label `logo`) | Yes |
| `weights/player_detector.pt` | Player YOLO (containment) | Yes |
| `weights/logo_classifier.pth` | ResNet-50 brand classifier | Yes |
| `weights/logo_detector_9_datasets.pt` | Optional 1-class checkpoint trained on the 9 match-dataset baseline | Swap in via `--logo-weights` if desired |
| `weights/logo_detector_all_datasets.pt` | Optional 1-class checkpoint trained on the larger merged set | Same |

Retrain → replace the matching file under `weights/` (or pass a custom path on the CLI).

---

## Results gallery

Tracked figures under `results/` (not the same as `outputs/`, which holds per-video pipeline runs and is gitignored).

```
results/
├── custom-pipeline/
│   ├── detector/          # 1-class logo YOLO train/eval figures
│   └── classifier/        # placeholder for logo_classifier charts
└── one-shot-detector-classifier/   # multi-class detect+classify figures
```

### Custom pipeline — logo detector (`results/custom-pipeline/detector/`)

From `Logo_Detector_Train_Colab.ipynb` (1-class `logo` YOLO).

| File | What it shows |
|------|----------------|
| [`9-custom-datasets-overview.png`](results/custom-pipeline/detector/9-custom-datasets-overview.png) | Cumulative mAP50 / mAP50-95 / Precision / Recall as the **9 match-dataset baseline** is built up dataset-by-dataset |
| [`all-datasets-performance-overview.png`](results/custom-pipeline/detector/all-datasets-performance-overview.png) | Same cumulative tracking for the **larger merged “all datasets”** train (includes the big football logo set + match zips) |
| [`all-datasets-eval-curves.png`](results/custom-pipeline/detector/all-datasets-eval-curves.png) | Consolidated validation curves for the all-datasets model: Precision–Recall, F1–Confidence, Precision–Confidence, Recall–Confidence (mAP50 ≈ 0.80) |
| [`all-datasets-validation-batch1-preds.jpg`](results/custom-pipeline/detector/all-datasets-validation-batch1-preds.jpg) | Ultralytics val-batch prediction mosaic (batch 1) — ground-truth vs predicted `logo` boxes |
| [`all-datasets-validation-batch2-preds.jpg`](results/custom-pipeline/detector/all-datasets-validation-batch2-preds.jpg) | Same for validation batch 2 |
| [`example-validation-prediction-batch0-1.png`](results/custom-pipeline/detector/example-validation-prediction-batch0-1.png) | Single-frame example prediction from val batch 0 |
| [`example-validation-prediction-batch0-2.png`](results/custom-pipeline/detector/example-validation-prediction-batch0-2.png) | Second single-frame example from val batch 0 |
| [`example-validation-prediction-batch0-3.png`](results/custom-pipeline/detector/example-validation-prediction-batch0-3.png) | Third single-frame example from val batch 0 |

Corresponding optional checkpoints: `weights/logo_detector_9_datasets.pt`, `weights/logo_detector_all_datasets.pt` (swap in with `--logo-weights`).

### Custom pipeline — classifier (`results/custom-pipeline/classifier/`)

Empty placeholder (`.gitkeep` only). Drop logo_classifier training curves / confusion matrices here when you export them from `Logo_Classifier_Train_Colab.ipynb`.

### One-shot multi-class detector+classifier (`results/one-shot-detector-classifier/`)

From `OneShot_MultiClass_Detector_Colab.ipynb` (single YOLO head that localizes **and** predicts brand class).

| File | What it shows |
|------|----------------|
| [`performance-overview.png`](results/one-shot-detector-classifier/performance-overview.png) | Localization vs brand-classification breakdown on the baseline match sets: localization P/R/F1 plus classification accuracy on correctly localized hits |
| [`eval-curves.png`](results/one-shot-detector-classifier/eval-curves.png) | Multi-class YOLO validation curves (PR / F1 / P / R style overview for the one-shot run) |

---

## Training (Colab notebooks)

Open any notebook from the `final` branch on Colab (each notebook has an **Open in Colab** badge). Use a **GPU (T4)** runtime.

| Notebook | What it trains / does | Output you bring back |
|----------|----------------------|------------------------|
| [`Logo_Detector_Train_Colab.ipynb`](notebooks/Logo_Detector_Train_Colab.ipynb) | 1-class YOLOv8 logo detector; upload Roboflow zips; remap all classes → `logo`; incremental / batch train + val metrics | `best.pt` → `weights/logo_detector.pt` |
| [`Logo_Classifier_Train_Colab.ipynb`](notebooks/Logo_Classifier_Train_Colab.ipynb) | ResNet logo_classifier only (no YOLO) | `logo_classifier.pth` → `weights/` |
| [`Player_Detector_Train_Colab.ipynb`](notebooks/Player_Detector_Train_Colab.ipynb) | Player YOLO on Roboflow `soccer-iqjx5` v2 | `best.pt` → `weights/player_detector.pt` |
| [`OneShot_MultiClass_Detector_Colab.ipynb`](notebooks/OneShot_MultiClass_Detector_Colab.ipynb) | One multi-class YOLO (detect **and** brand ID); localization vs classification metrics | `best.pt` for alternate path (not required by `run_pipeline.sh`) |
| [`OWL_Match_Labeler_Colab.ipynb`](notebooks/OWL_Match_Labeler_Colab.ipynb) | OWLv2 few-shot labeling per match → YOLO export for detector data | Dataset zip into `datasets/` / Colab upload |

Typical data flow for the **default** models:

1. Label logos (Roboflow and/or OWL notebook) → YOLO zip in `datasets/` or Colab upload.
2. Train 1-class detector in `Logo_Detector_Train_Colab`.
3. Train brand classifier in `Logo_Classifier_Train_Colab` (full vocab).
4. Train / refresh player detector if needed.
5. Drop new weights into `weights/` and re-run `./run_pipeline.sh`.

---

## Alternate: one-shot multi-class YOLO

Use when you want **one** YOLO head that both finds logos and predicts brand class (e.g. `Emirates`, `Hyundai` as separate classes). This path does **not** use `logo_classifier.pth` and does **not** produce the presence formula used by the main pipeline unless you wire that yourself.

**Colab:** `notebooks/OneShot_MultiClass_Detector_Colab.ipynb`  
**Local train / video:**

```bash
# Train on a multi-class Roboflow zip (keeps brand class names)
python scripts/train_and_render_brand_logos.py train \
  --data datasets/SomeMatch.v1i.yolov8.zip \
  --epochs 50 --name atletico_brands

# Render a clip
python scripts/train_and_render_brand_logos.py video \
  --weights outputs/runs/atletico_brands/weights/best.pt \
  --video videos/athletico_real_2023.mp4 \
  --start-minute 0 --end-minute 10 \
  --out outputs/oneshot_preds.mp4 \
  --require-player --player-weights weights/player_detector.pt --skip-wide
```

---

## Match-brand restriction (Wikipedia)

`scripts/match_brands.py` scrapes each club’s Wikipedia “kit suppliers and shirt sponsors” table for a season, maps names onto the classifier vocabulary, and (when used from the pipeline) **masks logits** so softmax only runs over that subset (+ `--extra-brands` + `unknown`).

```bash
# Standalone scrape → JSON
python scripts/match_brands.py \
  --clubs "Atlético Madrid" "Real Madrid CF" \
  --season 2023-24 \
  --extra-brands "ea sports" \
  --out outputs/match_brands.json
```

Important:

- Does **not** change training. Keep classifier training on the full vocabulary.
- Brands that never appear in the classifier vocab cannot be recovered by masking alone — you need fine-tuning or the multi-class path for those names.
- When `--clubs` is used, the pipeline also writes `match_brands.json` under the run’s `--out-dir`.

---

## Presence score

For each accepted logo hit:

\[
\text{presence} = d \times c \times s \times q \times m
\]

| Symbol | Name | Meaning |
|--------|------|---------|
| \(d\) | `det_conf` | Logo YOLO confidence |
| \(c\) | `cls_conf` | Classifier top-1 softmax (temperature-scaled; halved if brand is `unknown`) |
| \(s\) | `size` | \(\mathrm{clip}(\sqrt{\text{area\_frac}/0.015},\,0.1,\,1)\) — larger logos weigh more |
| \(q\) | `clarity` | \(\mathrm{clip}(\mathrm{LaplacianVar}(\text{crop})/250,\,0.1,\,1)\) — sharper crops weigh more |
| \(m\) | `margin` | \(\mathrm{clip}((p_1-p_2)/0.3,\,0.1,\,1)\) — top-1 vs top-2 gap; ambiguous IDs down-weighted |

Per-brand chart metric:

\[
\text{presence\_score} = \text{avg\_presence} \times \text{duration\_s}
\]

- **avg_presence** — mean hit quality for that brand  
- **duration_s** — unique frames with ≥1 hit of that brand ÷ fps (on-screen time)  

CSV/JSON also keep raw `count`, `frames_present`, `total_presence`, and `max_presence`.

---

## Outputs explained

Default wrapper directory: `outputs/<video_stem>_pipeline_presence/`

| File | Contents |
|------|----------|
| `*_pipeline.mp4` | Annotated video (player/logo boxes + brand labels) |
| `logo_classes_montage.jpg` | Top crops per brand ranked by presence |
| `presence_scores_chart.jpg` | Bar chart of avg presence by brand |
| `presence_by_brand.csv` | Per-brand count / frames / duration / avg / presence_score / sum / max |
| `presence_summary.json` | Run metadata, formula, brand list, aggregates |
| `hits.csv` | One row per detection (frame, box, brand, components) |
| `README_presence.txt` | Short human-readable summary |
| `match_brands.json` | Present when `--clubs` / `--manual-brands` was used |

Local multi-class training writes under `outputs/runs/<name>/` (Ultralytics layout: `weights/best.pt`, plots, `results.csv`).

---

## Scripts reference

| Path | Role |
|------|------|
| `run_pipeline.sh` | Bash wrapper: `--video` + default weights → `outputs/<video_stem>_pipeline_presence/`, forwards extra CLI flags |
| `scripts/render_detect_classify_presence.py` | Full detect → contain → classify → presence → video/artifacts |
| `scripts/match_brands.py` | Wikipedia kit/sponsor scrape → brand list / JSON; used by the pipeline for logit masking |
| `scripts/train_and_render_brand_logos.py` | Subcommands `train` and `video` for multi-class brand YOLO |

Each script has a long module docstring with inputs, outputs, and copy-paste examples.

---

## Git / LFS notes

| Pattern | Tracked? | Why |
|---------|----------|-----|
| `weights/*.pt`, `weights/logo_classifier.pth` | Yes (`.pth` via LFS) | Needed to run inference out of the box |
| `results/**` | Yes | Paper / README figures for detector & one-shot eval |
| `videos/*`, `datasets/*`, `outputs/*` | No (folders kept via `.gitkeep`) | Large / local / regenerable |
| `*.mp4`, `*.zip` | Ignored globally | Same |
| `.venv/`, `.idea/`, `runs/` | Ignored | Local tooling |

```bash
git checkout final
git pull
git lfs pull   # if logo_classifier.pth is an LFS pointer
```

---

## Suggested workflow (from zero)

1. Clone `final`, create venv, install deps, `git lfs pull`.
2. Copy a match MP4 into `videos/`.
3. Confirm `weights/logo_detector.pt`, `player_detector.pt`, and `logo_classifier.pth` exist.
4. `./run_pipeline.sh --video videos/<match>.mp4 --start-minute 0 --end-minute 5` and inspect `outputs/<match>_pipeline_presence/`.
5. Re-run with `--clubs ... --match-season ...` for a match-specific brand prior.
6. When labels improve: retrain via the Colab notebooks, replace files under `weights/`, re-run.
