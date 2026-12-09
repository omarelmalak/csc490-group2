# Jersey logo pipeline

End-to-end system for soccer broadcast video: find logos on players, name the brand, and score how strongly each brand appears (quality × on-screen duration).

**Default path (what you usually run):**

```
match video
  → player YOLO          (where are the players?)
  → 1-class logo YOLO    (where are logos? class = "logo" only)
  → containment filter   (keep logos that sit on a player)
  → logo_classifier      (ResNet-50 brand ID on each crop)
  → presence scores      (per hit + duration-aware brand aggregates)
  → annotated MP4 + charts/CSVs + step timings
```

Overlay on the output video: **logo boxes only**, labeled with brand + presence (no player boxes).

There is also an **alternate one-shot path**: a single multi-class YOLO that both localizes and names the brand (no ResNet). Useful for experiments; the presence pipeline above is the main product path.

Branch intended for use: **`final`**.

## Dataset inputs by Colab notebook (quick reference)

[![Dataset & Roboflow Tracking Sheet](https://img.shields.io/badge/Open-Dataset%20%26%20Roboflow%20Tracking%20Sheet-34A853?style=for-the-badge&logo=google-sheets&logoColor=white)](https://docs.google.com/spreadsheets/d/1aFTflmiIrB43JPFam8_wSHL7xt5BLDmXt1YirBrDbgg/edit?usp=sharing)

This sheet is the canonical record of dataset construction and Roboflow exports used across runs. Folder layout for local zips: [`datasets/README.md`](datasets/README.md).

| Notebook | Primary dataset input(s) |
|----------|---------------------------|
| `notebooks/Logo_Detector_Train_Colab.ipynb` | Roboflow YOLOv8 `.zip` logo datasets (`datasets/custom-matches/` ± `pre-existing-logos/`), remapped to single class `logo` |
| `notebooks/Logo_Classifier_Train_Colab.ipynb` | Brand logo classification image dataset (full class vocabulary) for ResNet training |
| `notebooks/Player_Detector_Train_Colab.ipynb` | Roboflow `soccer-iqjx5` v2 player dataset (YOLOv8 format) |
| `notebooks/OneShot_MultiClass_Detector_Colab.ipynb` | Multi-class Roboflow YOLOv8 `.zip` datasets that keep brand class names |
| `notebooks/OWL_Match_Labeler_Colab.ipynb` | Match frames + text prompts for OWLv2 few-shot labeling → YOLO exports into `custom-matches/` |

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

`weights/player_detector.pt` finds players (Roboflow `soccer-iqjx5` v2). Used for containment only — not drawn on the output video.

### 2. Logo localization (1-class)

Default: `weights/logo_detector_9_datasets.pt` — class-agnostic YOLOv8 (`logo` only). Brand ID is *not* decided here.

### 3. Containment + filters

Keep logo boxes that overlap an (optionally padded) player box (`--contain-thr`, default `0.40`), plus:

| Flag | Role |
|------|------|
| `--logo-conf` | Drop weak logo detections (default `0.45`) |
| `--max-box-area` | Drop huge boxes (default `0.25` of frame) |
| `--skip-wide` | Drop wide grass shots (`--green-ratio-wide`) |
| `--cls-conf-min` | Drop weak classifier top-1 scores (default `0.12`) |

### 4. Brand classification

Crops → `weights/logo_classifier_final.pth` (ResNet-50). Optional Wikipedia kit/sponsor subset via `--clubs` + `--match-season` (inference prior only).

### 5. Presence + timings

Per-hit presence, then per-brand **quality × duration** chart. Every frame also records step timings (player / logo / filtration / classify / presence / e2e) → CSV + bar chart.

---

## Repository layout

```
csc490-group2/
├── README.md
├── run_pipeline.sh           ← --video → outputs/<stem>_pipeline_presence/
├── scripts/
│   ├── render_detect_classify_presence.py
│   ├── match_brands.py
│   └── train_and_render_brand_logos.py
├── notebooks/                ← Colab trainers / OWL labeler
├── weights/                  ← see weights/README.md
├── results/                  ← tracked figures (see results/README.md)
│   ├── custom-pipeline/
│   │   ├── detector/
│   │   ├── classifier/
│   │   └── example-script-output/
│   └── one-shot-detector-classifier/
├── datasets/                 ← see datasets/README.md (zips gitignored)
│   ├── custom-matches/
│   └── pre-existing-logos/
├── videos/                   ← match MP4s (gitignored)
└── outputs/                  ← per-run renders (gitignored)
```

---

## What the empty folders are for

| Folder | You put here | Notes |
|--------|--------------|-------|
| **`videos/`** | Match broadcast MP4s | Contents gitignored; required for `./run_pipeline.sh --video ...` |
| **`datasets/custom-matches/`** | Our match-labeled Roboflow YOLOv8 zips | See [`datasets/README.md`](datasets/README.md) |
| **`datasets/pre-existing-logos/`** | Third-party / public logo Roboflow zips | Same |
| **`outputs/`** | Pipeline run folders | Created as `outputs/<video_stem>_pipeline_presence/` |

`run_pipeline.sh` is **match-agnostic**: pass `--video`; out-dir is derived from the video filename stem.

---

## Setup

```bash
cd csc490-group2
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch torchvision ultralytics opencv-python pillow numpy pandas pyyaml requests
```

Clone notes: checkout **`final`**, then `git lfs pull` for `*.pth` classifiers.

---

## Run the pipeline (inference)

### Quick start

```bash
cp /path/to/some_match.mp4 videos/

./run_pipeline.sh --video videos/some_match.mp4
```

Defaults from the wrapper: `logo_detector_9_datasets.pt`, `player_detector.pt`, `logo_classifier_final.pth`, minutes **0–30**, `--skip-wide`, out-dir `outputs/<stem>_pipeline_presence/`.

### With Wikipedia match-brand subset

```bash
./run_pipeline.sh --video videos/athletico_real_2023.mp4 \
  --clubs "Atlético Madrid" "Real Madrid CF" \
  --match-season 2023-24
```

`--clubs` must be English Wikipedia page titles. Do **not** pass `--extra-brands` unless you intentionally want overlays (e.g. EA Sports) beyond the kit table.

### Direct Python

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

| Flag | Wrapper default | Meaning |
|------|-----------------|---------|
| `--start-minute` / `--end-minute` | `0` / `30` | Clip window |
| `--logo-conf` | `0.45` | Logo YOLO confidence |
| `--player-conf` | `0.25` | Player YOLO confidence |
| `--contain-thr` | `0.40` | Min logo∩player overlap |
| `--cls-conf-min` | `0.12` | Min classifier top-1 |
| `--max-box-area` | `0.25` | Max logo area fraction |
| `--skip-wide` | on (wrapper) | Wide-shot grass filter |
| `--device` | auto | `cuda:0` / `mps` / `cpu` |

---

## Weights

See [`weights/README.md`](weights/README.md).

| File | Role | Default in `run_pipeline.sh`? |
|------|------|-------------------------------|
| `logo_detector_9_datasets.pt` | 1-class logo YOLO (9-match baseline) | Yes |
| `player_detector.pt` | Player YOLO | Yes |
| `logo_classifier_final.pth` | ResNet-50 brand classifier | Yes |
| `logo_detector_all_datasets.pt` | 1-class logo YOLO (larger merge) | Optional |
| `logo_detector.pt` / `logo_classifier.pth` | Legacy checkpoints | Optional |

---

## Results gallery

Full file-by-file index: [`results/README.md`](results/README.md).

```
results/
├── custom-pipeline/
│   ├── detector/                 # 1-class YOLO train/eval curves + val preds
│   ├── classifier/               # ResNet train/eval + example classifications
│   └── example-script-output/    # sample 0–30 min presence + timing artifacts
└── one-shot-detector-classifier/ # multi-class detect+classify metrics
```

### Detector highlights

| File | What |
|------|------|
| [`9-custom-datasets-overview.png`](results/custom-pipeline/detector/9-custom-datasets-overview.png) | Cumulative metrics — 9 match datasets |
| [`all-datasets-performance-overview.png`](results/custom-pipeline/detector/all-datasets-performance-overview.png) | Cumulative metrics — all datasets |
| [`all-datasets-eval-curves.png`](results/custom-pipeline/detector/all-datasets-eval-curves.png) | PR / F1 / P / R curves |
| Val-batch / example prediction images | Qualitative logo boxes |
| [`example-detector-with-player-boxes.jpg`](results/custom-pipeline/detector/example-detector-with-player-boxes.jpg) | Player + logo boxes (containment context) |

### Classifier highlights

| File | What |
|------|------|
| [`20-epoch-training-evals.jpeg`](results/custom-pipeline/classifier/20-epoch-training-evals.jpeg) | ~20-epoch eval curves |
| [`20-epoch-training-result.jpeg`](results/custom-pipeline/classifier/20-epoch-training-result.jpeg) | Training result snapshot |
| [`9-datasets-and-kaggle-aggregate-per-class.jpeg`](results/custom-pipeline/classifier/9-datasets-and-kaggle-aggregate-per-class.jpeg) | Aggregate per-class view |
| [`9-datasets-per-class-distributions.jpeg`](results/custom-pipeline/classifier/9-datasets-per-class-distributions.jpeg) | Per-class distributions |
| [`classified-examples.jpeg`](results/custom-pipeline/classifier/classified-examples.jpeg) | Example classified crops |

### Example full-pipeline run

[`results/custom-pipeline/example-script-output/`](results/custom-pipeline/example-script-output/) — Atlético vs Real Madrid 2023 sample (charts, CSVs, timings; **MP4 gitignored**).

### One-shot

| File | What |
|------|------|
| [`performance-overview.png`](results/one-shot-detector-classifier/performance-overview.png) | Localization vs classification breakdown |
| [`eval-curves.png`](results/one-shot-detector-classifier/eval-curves.png) | Multi-class curves |
| [`noisy-one-shot-example.jpg`](results/one-shot-detector-classifier/noisy-one-shot-example.jpg) | Crowded frame with overlapping multi-class boxes |

---

## Training (Colab notebooks)

Open any notebook from `final` on Colab (GPU T4). Each has an Open-in-Colab badge.

| Notebook | Trains / does | Bring back |
|----------|---------------|------------|
| [`Logo_Detector_Train_Colab.ipynb`](notebooks/Logo_Detector_Train_Colab.ipynb) | 1-class `logo` YOLO | `best.pt` → `logo_detector_9_datasets.pt` / `all` / legacy |
| [`Logo_Classifier_Train_Colab.ipynb`](notebooks/Logo_Classifier_Train_Colab.ipynb) | ResNet classifier | `logo_classifier_final.pth` |
| [`Player_Detector_Train_Colab.ipynb`](notebooks/Player_Detector_Train_Colab.ipynb) | Player YOLO | `player_detector.pt` |
| [`OneShot_MultiClass_Detector_Colab.ipynb`](notebooks/OneShot_MultiClass_Detector_Colab.ipynb) | Multi-class YOLO | Alternate `best.pt` |
| [`OWL_Match_Labeler_Colab.ipynb`](notebooks/OWL_Match_Labeler_Colab.ipynb) | Few-shot labeling | Dataset zip → `datasets/custom-matches/` |

---

## Alternate: one-shot multi-class YOLO

```bash
python scripts/train_and_render_brand_logos.py train \
  --data datasets/custom-matches/SomeMatch.v1i.yolov8.zip \
  --epochs 50 --name brand_run

python scripts/train_and_render_brand_logos.py video \
  --weights outputs/runs/brand_run/weights/best.pt \
  --video videos/some_match.mp4 \
  --start-minute 0 --end-minute 10 \
  --out outputs/oneshot_preds.mp4 \
  --require-player --player-weights weights/player_detector.pt --skip-wide
```

Does **not** use `logo_classifier_final.pth` or the duration-aware presence chart unless you wire that yourself.

---

## Match-brand restriction (Wikipedia)

`scripts/match_brands.py` scrapes each club’s kit/sponsor wikitable for a season and maps brands onto the classifier vocab for logit masking.

```bash
python scripts/match_brands.py \
  --clubs "Atlético Madrid" "Real Madrid CF" \
  --season 2023-24 \
  --out outputs/match_brands.json
```

Inference-only — does not change training. Pipeline writes `match_brands.json` into the run out-dir when `--clubs` is set.

---

## Presence score

**Per detection:**

\[
\text{presence} = d \times c \times s \times q \times m
\]

| Symbol | Name | Meaning |
|--------|------|---------|
| \(d\) | `det_conf` | Logo YOLO confidence |
| \(c\) | `cls_conf` | Classifier top-1 (halved if `unknown`) |
| \(s\) | `size` | Larger boxes weigh more |
| \(q\) | `clarity` | Laplacian sharpness of crop |
| \(m\) | `margin` | Top-1 vs top-2 gap |

**Per brand (chart ranking):**

\[
\text{presence\_score} = \text{avg\_presence} \times \text{duration\_s}
\]

- `avg_presence` — mean hit quality  
- `duration_s` — unique frames with that brand ÷ fps  

---

## Outputs explained

Directory: `outputs/<video_stem>_pipeline_presence/`

| File | Contents |
|------|----------|
| `*_pipeline.mp4` | Logo-only boxes: `brand \| presence X.XX` |
| `presence_scores_chart.jpg` | Brand bars = avg × duration |
| `timing_steps_chart.jpg` | Mean ms per pipeline step |
| `timing_by_frame.csv` / `timing_summary.json` | Per-frame + aggregate timings |
| `logo_classes_montage.jpg` | Top crops per brand |
| `presence_by_brand.csv` | count / frames / duration / avg / presence_score / sum / max |
| `presence_summary.json` | Full metadata + formula + brands + timing |
| `hits.csv` | Per-detection rows |
| `match_brands.json` | When `--clubs` / `--manual-brands` used |
| `README_presence.txt` | Human-readable summary |

---

## Scripts reference

| Path | Role |
|------|------|
| `run_pipeline.sh` | Generalized wrapper: `--video` + default weights → `outputs/<stem>_pipeline_presence/` |
| `scripts/render_detect_classify_presence.py` | Detect → contain → classify → presence + timings + charts |
| `scripts/match_brands.py` | Wikipedia sponsors → brand JSON / logit subset |
| `scripts/train_and_render_brand_logos.py` | Multi-class YOLO `train` / `video` |

---

## Git / LFS notes

| Pattern | Tracked? | Why |
|---------|----------|-----|
| `weights/*.pt`, `weights/*.pth` | Yes (`.pth` via LFS) | Inference out of the box |
| `results/**` (except `*.mp4`) | Yes | Figures + example CSVs/charts |
| `datasets/README.md` + folder placeholders | Yes | Index; zips ignored |
| `videos/*`, `datasets/**/*.zip`, `outputs/*`, `*.mp4` | No | Large / local |

```bash
git checkout final
git pull
git lfs pull
```

---

## Suggested workflow (from zero)

1. Clone `final`, venv, deps, `git lfs pull`.
2. Copy a match MP4 into `videos/`.
3. Confirm default weights: `logo_detector_9_datasets.pt`, `player_detector.pt`, `logo_classifier_final.pth`.
4. `./run_pipeline.sh --video videos/<match>.mp4 --clubs "Club A" "Club B" --match-season 2023-24`
5. Inspect `outputs/<match>_pipeline_presence/` (charts, timings, video).
6. Retrain via Colab as needed; drop new weights under `weights/`; re-run.
