# Results gallery

Tracked training / evaluation figures and one example pipeline run summary.  
This is **not** `outputs/` (gitignored per-video renders). Put durable paper/README visuals here.

[![Dataset & Roboflow Tracking Sheet](https://img.shields.io/badge/Open-Dataset%20%26%20Roboflow%20Tracking%20Sheet-34A853?style=for-the-badge&logo=google-sheets&logoColor=white)](https://docs.google.com/spreadsheets/d/1aFTflmiIrB43JPFam8_wSHL7xt5BLDmXt1YirBrDbgg/edit?usp=sharing)

```
results/
├── README.md                          ← this file
├── custom-pipeline/
│   ├── example-final-output-presence.jpg  # README cover — logo + presence overlay
│   ├── detector/                      # 1-class logo YOLO train/eval
│   ├── classifier/                    # ResNet logo_classifier train/eval
│   └── example-script-output/         # sample full-pipeline artifacts (+ LFS MP4)
└── one-shot-detector-classifier/      # multi-class detect+classify experiment
```

---

## Final output cover (`custom-pipeline/`)

| File | What it shows |
|------|----------------|
| [`example-final-output-presence.jpg`](custom-pipeline/example-final-output-presence.jpg) | Example **finished pipeline** frame: logo-only boxes labeled `brand \| presence X.XX` (letterboxed bars cropped). Used as the README hero image. |

---

## Custom pipeline — detector (`custom-pipeline/detector/`)

From `notebooks/Logo_Detector_Train_Colab.ipynb` (class remapped to `logo`).

| File | What it shows |
|------|----------------|
| [`9-custom-datasets-overview.png`](custom-pipeline/detector/9-custom-datasets-overview.png) | Cumulative mAP / precision / recall while building the **9 match-dataset** baseline |
| [`all-datasets-performance-overview.png`](custom-pipeline/detector/all-datasets-performance-overview.png) | Cumulative metrics for the larger **all-datasets** merge |
| [`all-datasets-eval-curves.png`](custom-pipeline/detector/all-datasets-eval-curves.png) | PR / F1 / P / R validation curves (all-datasets) |
| [`all-datasets-validation-batch1-preds.jpg`](custom-pipeline/detector/all-datasets-validation-batch1-preds.jpg) | Val-batch prediction mosaic |
| [`all-datasets-validation-batch2-preds.jpg`](custom-pipeline/detector/all-datasets-validation-batch2-preds.jpg) | Val-batch prediction mosaic |
| [`example-validation-prediction-batch0-1.png`](custom-pipeline/detector/example-validation-prediction-batch0-1.png) | Single-frame val example |
| [`example-validation-prediction-batch0-2.png`](custom-pipeline/detector/example-validation-prediction-batch0-2.png) | Single-frame val example |
| [`example-validation-prediction-batch0-3.png`](custom-pipeline/detector/example-validation-prediction-batch0-3.png) | Single-frame val example |
| [`example-detector-with-player-boxes.jpg`](custom-pipeline/detector/example-detector-with-player-boxes.jpg) | Qualitative broadcast frame: **player** boxes + **logo** boxes (shows containment context before classify/presence) |

Matching weights: `weights/logo_detector_9_datasets.pt`, `weights/logo_detector_all_datasets.pt`, `weights/player_detector.pt`.

---

## Custom pipeline — classifier (`custom-pipeline/classifier/`)

From `notebooks/Logo_Classifier_Train_Colab.ipynb` → `weights/logo_classifier_final.pth`.

| File | What it shows |
|------|----------------|
| [`20-epoch-training-evals.jpeg`](custom-pipeline/classifier/20-epoch-training-evals.jpeg) | Training / validation evaluation curves over ~20 epochs |
| [`20-epoch-training-result.jpeg`](custom-pipeline/classifier/20-epoch-training-result.jpeg) | Summary training result snapshot |
| [`9-datasets-and-kaggle-aggregate-per-class.jpeg`](custom-pipeline/classifier/9-datasets-and-kaggle-aggregate-per-class.jpeg) | Aggregate per-class view (9 match sets + Kaggle-style data) |
| [`9-datasets-per-class-distributions.jpeg`](custom-pipeline/classifier/9-datasets-per-class-distributions.jpeg) | Per-class distribution on the 9-dataset split |
| [`classified-examples.jpeg`](custom-pipeline/classifier/classified-examples.jpeg) | Example crops with predicted brand labels |

---

## Example script output (`custom-pipeline/example-script-output/`)

Artifacts from a full presence-pipeline run on `athletico_real_2023.mp4` (minutes 0–30) using:

- `weights/logo_detector_9_datasets.pt`
- `weights/player_detector.pt`
- `weights/logo_classifier_final.pth`
- Wikipedia match brands for Atlético Madrid + Real Madrid CF, season 2023–24

| File | What it shows |
|------|----------------|
| [`presence_scores_chart.jpg`](custom-pipeline/example-script-output/presence_scores_chart.jpg) | Duration-aware brand presence (`avg × duration_s`) |
| [`timing_steps_chart.jpg`](custom-pipeline/example-script-output/timing_steps_chart.jpg) | Mean ms per pipeline step (player / logo / filter / classify / presence / e2e) |
| [`logo_classes_montage.jpg`](custom-pipeline/example-script-output/logo_classes_montage.jpg) | Top crops per brand by presence |
| [`presence_by_brand.csv`](custom-pipeline/example-script-output/presence_by_brand.csv) | Per-brand stats |
| [`presence_summary.json`](custom-pipeline/example-script-output/presence_summary.json) | Full run metadata |
| [`timing_summary.json`](custom-pipeline/example-script-output/timing_summary.json) / [`timing_by_frame.csv`](custom-pipeline/example-script-output/timing_by_frame.csv) | Timing aggregates + per-frame rows |
| [`hits.csv`](custom-pipeline/example-script-output/hits.csv) | Per-detection rows |
| [`match_brands.json`](custom-pipeline/example-script-output/match_brands.json) | Scraped / mapped match brands |
| [`README_presence.txt`](custom-pipeline/example-script-output/README_presence.txt) | Human-readable run summary |
| [`athletico_real_2023_0_30min_pipeline.mp4`](custom-pipeline/example-script-output/athletico_real_2023_0_30min_pipeline.mp4) | Annotated 0–30 min render (logo boxes + presence); tracked via **Git LFS** (`git lfs pull`) |

Other MP4s remain gitignored. Re-run `./run_pipeline.sh --video ...` to regenerate under `outputs/<stem>_pipeline_presence/`.

---

## One-shot multi-class (`one-shot-detector-classifier/`)

From `notebooks/OneShot_MultiClass_Detector_Colab.ipynb` (single YOLO head: detect + brand class).

| File | What it shows |
|------|----------------|
| [`performance-overview.png`](one-shot-detector-classifier/performance-overview.png) | Localization P/R/F1 vs brand-classification accuracy on localized hits |
| [`eval-curves.png`](one-shot-detector-classifier/eval-curves.png) | Multi-class validation curves overview |
| [`noisy-one-shot-example.jpg`](one-shot-detector-classifier/noisy-one-shot-example.jpg) | Qualitative failure mode: crowded tunnel frame with many overlapping multi-class brand boxes (noisy one-shot vs cleaner detect→classify path) |
