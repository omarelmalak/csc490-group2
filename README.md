<div align="center">

# Jersey Logo Pipeline

**Detect → contain → classify → presence** on soccer broadcast video

<img src="results/custom-pipeline/example-final-output-presence.jpg" alt="Final pipeline output — logo boxes with brand and presence scores" width="920">

<br>

[![Dataset Sheet](https://img.shields.io/badge/Open-Dataset%20%26%20Roboflow%20Sheet-34A853?style=for-the-badge&logo=google-sheets&logoColor=white)](https://docs.google.com/spreadsheets/d/1aFTflmiIrB43JPFam8_wSHL7xt5BLDmXt1YirBrDbgg/edit?usp=sharing)
&nbsp;
[![Results Gallery](https://img.shields.io/badge/Results-Gallery-0A66C2?style=for-the-badge)](results/README.md)
&nbsp;
[![YOLOv8](https://img.shields.io/badge/Detector-YOLOv8-00FFFF?style=for-the-badge&logo=ultralytics&logoColor=black)](notebooks/Logo_Detector_Train_Colab.ipynb)
&nbsp;
[![ResNet](https://img.shields.io/badge/Classifier-ResNet--50-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](notebooks/Logo_Classifier_Train_Colab.ipynb)

<br>

[▶ Example 0–30 min render (LFS)](results/custom-pipeline/example-script-output/athletico_real_2023_0_30min_pipeline.mp4)
&nbsp;·&nbsp;
[Datasets README](datasets/README.md)
&nbsp;·&nbsp;
[Weights README](weights/README.md)
&nbsp;·&nbsp;
Default match demo **Atlético vs Real Madrid 2023**

<br>

CSC 490 · Jersey logo presence scoring
&nbsp;·&nbsp;
`csc490-group2`

<br>

**Contributors**
&nbsp;·&nbsp;
[@omarelmalak](https://github.com/omarelmalak)
&nbsp;·&nbsp;
[@willejiang](https://github.com/willejiang)
&nbsp;·&nbsp;
[@Zakir-Muhammad](https://github.com/Zakir-Muhammad)
&nbsp;·&nbsp;
[@HarisFaisal123](https://github.com/HarisFaisal123)

</div>

---

End-to-end system for soccer broadcast video: find logos on players, name the brand, and score how strongly each brand appears (**quality × on-screen duration**).

```text
match video
  → player YOLO          (where are the players?)
  → 1-class logo YOLO    (logos only — class = "logo")
  → containment filter   (keep logos on players)
  → logo_classifier      (ResNet-50 brand ID)
  → presence scores      (per hit + duration-aware brand aggregates)
  → annotated MP4 + charts / CSVs / step timings
```

Output overlay: **logo boxes only**, labeled `brand | presence X.XX` (no player boxes drawn).

Alternate experiment path: a **one-shot multi-class YOLO** that detects and names brands in one head (no ResNet). The split pipeline above is the main product path.

Default branch: **`main`** (same tip as `final`).

---

## Screenshots

### Final pipeline output (logo boxes + presence)

![Final output with brand and presence labels](results/custom-pipeline/example-final-output-presence.jpg)

### Player + logo detection (containment context)

![Player and logo boxes](results/custom-pipeline/detector/example-detector-with-player-boxes.jpg)

### Presence + timing (example 0–30 min run)

| Duration-aware presence | Step timings (ms / frame) |
| --- | --- |
| ![Presence chart](results/custom-pipeline/example-script-output/presence_scores_chart.jpg) | ![Timing chart](results/custom-pipeline/example-script-output/timing_steps_chart.jpg) |

### Detector training

| 9-dataset cumulative | All-datasets cumulative | Eval curves |
| --- | --- | --- |
| ![9 datasets](results/custom-pipeline/detector/9-custom-datasets-overview.png) | ![All datasets](results/custom-pipeline/detector/all-datasets-performance-overview.png) | ![Curves](results/custom-pipeline/detector/all-datasets-eval-curves.png) |

### Classifier training

| 20-epoch evals | Classified crops | Per-class distributions |
| --- | --- | --- |
| ![Evals](results/custom-pipeline/classifier/20-epoch-training-evals.jpeg) | ![Examples](results/custom-pipeline/classifier/classified-examples.jpeg) | ![Distributions](results/custom-pipeline/classifier/9-datasets-per-class-distributions.jpeg) |

### One-shot multi-class (contrast)

| Metrics overview | Noisy crowded-frame example |
| --- | --- |
| ![One-shot metrics](results/one-shot-detector-classifier/performance-overview.png) | ![Noisy one-shot](results/one-shot-detector-classifier/noisy-one-shot-example.jpg) |

Full file index: [`results/README.md`](results/README.md).

---

## Dataset inputs by Colab notebook

[![Dataset & Roboflow Tracking Sheet](https://img.shields.io/badge/Open-Dataset%20%26%20Roboflow%20Tracking%20Sheet-34A853?style=for-the-badge&logo=google-sheets&logoColor=white)](https://docs.google.com/spreadsheets/d/1aFTflmiIrB43JPFam8_wSHL7xt5BLDmXt1YirBrDbgg/edit?usp=sharing)

Canonical log of dataset construction + Roboflow exports. Local zip layout: [`datasets/README.md`](datasets/README.md).

| Notebook | Primary dataset input(s) |
|----------|---------------------------|
| [`Logo_Detector_Train_Colab.ipynb`](notebooks/Logo_Detector_Train_Colab.ipynb) | `datasets/custom-matches/` ± `pre-existing-logos/` → remapped to `logo` |
| [`Logo_Classifier_Train_Colab.ipynb`](notebooks/Logo_Classifier_Train_Colab.ipynb) | Brand classification image set (full vocab) → ResNet |
| [`Player_Detector_Train_Colab.ipynb`](notebooks/Player_Detector_Train_Colab.ipynb) | Roboflow `soccer-iqjx5` v2 |
| [`OneShot_MultiClass_Detector_Colab.ipynb`](notebooks/OneShot_MultiClass_Detector_Colab.ipynb) | Multi-class Roboflow zips (keep brand names) |
| [`OWL_Match_Labeler_Colab.ipynb`](notebooks/OWL_Match_Labeler_Colab.ipynb) | Match frames + prompts → YOLO exports into `custom-matches/` |

---

## Table of contents

1. [From input video to output](#from-input-video-to-output)
2. [How it works](#how-it-works)
3. [Repository layout](#repository-layout)
4. [What the empty folders are for](#what-the-empty-folders-are-for)
5. [Setup](#setup)
6. [Run the pipeline (inference)](#run-the-pipeline-inference)
7. [Weights](#weights)
8. [Results gallery](#results-gallery)
9. [Training (Colab notebooks)](#training-colab-notebooks)
10. [Alternate: one-shot multi-class YOLO](#alternate-one-shot-multi-class-yolo)
11. [Match-brand restriction (Wikipedia)](#match-brand-restriction-wikipedia)
12. [Presence score](#presence-score)
13. [Outputs explained](#outputs-explained)
14. [Scripts reference](#scripts-reference)
15. [Git / LFS notes](#git--lfs-notes)

---

## From input video to output

There are **two** video paths in this repo. One builds training data; the other runs the finished presence pipeline.

### A) Build detector data (video → close-ups → labels → YOLO zip)

Lives in [`notebooks/OWL_Match_Labeler_Colab.ipynb`](notebooks/OWL_Match_Labeler_Colab.ipynb). Yes — the **frame extractor with the grass heuristic** is here (same rule as the older `frame_extractor.py` from data collection).

```text
match MP4
  → sample frames on a time interval (e.g. every N seconds in a minute window)
  → green-ratio heuristic (HSV grass mask)
        green_ratio > GREEN_RATIO_WIDE (default 0.40)  → wide_shots/   (skipped for labeling)
        otherwise                                       → close_ups/    (kept)
  → zip close_ups/
  → few-shot examples (examples.txt — click boxes on a few brands)
  → OWLv2 labels remaining close-ups
  → review / tune score cutoffs
  → export YOLO dataset → upload to Roboflow as datasets/custom-matches/*.zip
  → train 1-class logo detector in Logo_Detector_Train_Colab
```

**Heuristic (exactly):** for each sampled frame, convert BGR→HSV, count pixels in a green HSV range, divide by frame area → `green_ratio`. High green fraction ≈ far / wide pitch shot (little jersey detail) → discard. Lower green ≈ closer camera / more players → keep for OWL.

Settings in the notebook include `VIDEO_FILE`, `GREEN_RATIO_WIDE`, sample interval, start/duration minutes, and `FORCE_REEXTRACT`.

Then train classifiers / players as needed → drop weights into `weights/`.

### B) Run presence scoring (video → annotated MP4 + charts)

Once weights exist, use the local wrapper (no OWL / no frame extractor):

```text
videos/<match>.mp4
  → ./run_pipeline.sh --video ... [--clubs ... --match-season ...]
  → per frame:
        player YOLO → logo YOLO → containment + filters (--skip-wide uses the same green-ratio idea)
        → ResNet logo_classifier (optional Wikipedia brand mask)
        → presence per box; accumulate duration-aware brand scores
  → outputs/<stem>_pipeline_presence/
        *_pipeline.mp4
        presence_scores_chart.jpg
        timing_steps_chart.jpg
        presence_by_brand.csv / hits.csv / timing_*.{csv,json} / ...
```

`--skip-wide` at inference is the **same grass idea** as the OWL extractor (drop high-`green_ratio` frames), but it only skips processing for that frame in the presence video — it does not write a `close_ups/` dataset.

**Minimal inference command:**

```bash
./run_pipeline.sh --video videos/athletico_real_2023.mp4 \
  --clubs "Atlético Madrid" "Real Madrid CF" \
  --match-season 2023-24
```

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

```text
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
git checkout main
git lfs pull
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch torchvision ultralytics opencv-python pillow numpy pandas pyyaml requests
```

---

## Run the pipeline (inference)

### Quick start

```bash
cp /path/to/some_match.mp4 videos/

./run_pipeline.sh --video videos/some_match.mp4
```

Defaults: `logo_detector_9_datasets.pt`, `player_detector.pt`, `logo_classifier_final.pth`, minutes **0–30**, `--skip-wide`, out-dir `outputs/<stem>_pipeline_presence/`.

### With Wikipedia match-brand subset

```bash
./run_pipeline.sh --video videos/athletico_real_2023.mp4 \
  --clubs "Atlético Madrid" "Real Madrid CF" \
  --match-season 2023-24
```

`--clubs` must be English Wikipedia page titles. Skip `--extra-brands` unless you intentionally want overlays beyond the kit table.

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

```text
results/
├── custom-pipeline/
│   ├── detector/                 # 1-class YOLO train/eval + val preds
│   ├── classifier/               # ResNet train/eval + example crops
│   └── example-script-output/    # sample 0–30 min presence + timing (+ LFS MP4)
└── one-shot-detector-classifier/ # multi-class detect+classify metrics
```

Example full-pipeline artifacts: [`results/custom-pipeline/example-script-output/`](results/custom-pipeline/example-script-output/) (Atlético vs Real Madrid 2023). Pull the annotated MP4 with `git lfs pull`.

---

## Training (Colab notebooks)

Open any notebook from `main` on Colab (GPU T4). Each notebook has an Open-in-Colab badge.

| Notebook | Trains / does | Bring back |
|----------|---------------|------------|
| [`Logo_Detector_Train_Colab.ipynb`](notebooks/Logo_Detector_Train_Colab.ipynb) | 1-class `logo` YOLO | `best.pt` → `logo_detector_9_datasets.pt` / `all` |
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

```text
presence = d × c × s × q × m
```

| Symbol | Name | Meaning |
|--------|------|---------|
| `d` | `det_conf` | Logo YOLO confidence |
| `c` | `cls_conf` | Classifier top-1 (halved if `unknown`) |
| `s` | `size` | Larger boxes weigh more |
| `q` | `clarity` | Laplacian sharpness of crop |
| `m` | `margin` | Top-1 vs top-2 gap |

**Per brand (chart ranking):**

```text
presence_score = avg_presence × duration_s
```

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
| `results/**` | Yes (example MP4 via LFS) | Figures + sample run |
| `datasets/README.md` + folder placeholders | Yes | Index; zips ignored |
| `videos/*`, `datasets/**/*.zip`, `outputs/*`, most `*.mp4` | No | Large / local |

```bash
git checkout main
git pull
git lfs pull
```

Old pre-cleanup `main` history (if needed): branch `archive/messy-pre-final-main`.

---

## Suggested workflow (from zero)

1. Clone `main`, venv, deps, `git lfs pull`.
2. Copy a match MP4 into `videos/`.
3. Confirm defaults: `logo_detector_9_datasets.pt`, `player_detector.pt`, `logo_classifier_final.pth`.
4. `./run_pipeline.sh --video videos/<match>.mp4 --clubs "Club A" "Club B" --match-season 2023-24`
5. Inspect `outputs/<match>_pipeline_presence/` (charts, timings, video).
6. Retrain via Colab as needed; drop new weights under `weights/`; re-run.
