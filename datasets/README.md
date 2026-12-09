# Datasets

Local Roboflow YOLOv8 `.zip` exports used to train the logo / one-shot detectors.  
**Zip contents are gitignored** (large); this folder is a drop zone + index of what belongs where.

[![Dataset & Roboflow Tracking Sheet](https://img.shields.io/badge/Open-Dataset%20%26%20Roboflow%20Tracking%20Sheet-34A853?style=for-the-badge&logo=google-sheets&logoColor=white)](https://docs.google.com/spreadsheets/d/1aFTflmiIrB43JPFam8_wSHL7xt5BLDmXt1YirBrDbgg/edit?usp=sharing)

The spreadsheet is the canonical log of how each dataset was built, labeled, versioned on Roboflow, and which notebook / run consumed it.

---

## Layout

```
datasets/
├── README.md                 ← this file (tracked)
├── custom-matches/           ← match-specific Roboflow exports (our labeling)
└── pre-existing-logos/       ← public / third-party logo Roboflow projects
```

Put downloaded Roboflow YOLOv8 zips into the matching subfolder, then upload them in Colab or point local train scripts at the path.

---

## `custom-matches/`

**What:** Per-match jersey-logo detection datasets we built for this project (broadcast frames → Roboflow YOLOv8 export).

**Where they come from:**

1. Match video frames / stills for specific fixtures  
2. Labeling via Roboflow and/or `notebooks/OWL_Match_Labeler_Colab.ipynb`  
3. Export as YOLOv8 Detection zip from Roboflow  

**Typical use:**

- `Logo_Detector_Train_Colab.ipynb` — remap classes → single `logo`, train 1-class detector (9-dataset baseline lives here)  
- `OneShot_MultiClass_Detector_Colab.ipynb` — keep brand class names for one-shot detect+classify  

**Files currently expected in this folder (names may match Roboflow project titles):**

| Zip | Notes |
|-----|--------|
| `Barcelona vs Mallorca.v1i.yolov8.zip` | Match-specific logo labels |
| `Cadiz vs Atletico Madrid.v1i.yolov8.zip` | Match-specific |
| `Girona vs Atletico Madrid.v1i.yolov8.zip` | Match-specific |
| `Las Palmas vs. Almeria.v1i.yolov8.zip` | Match-specific |
| `Rayo Vallecano vs Real Betis.v2i.yolov8.zip` | Match-specific |
| `Real Madrid vs Atletico Madrid 1.zip` | Match-specific |
| `Real Madrid vs Atletico Madrid 2.zip` | Match-specific |
| `Real Sociedad vs Real Madrid.v2i.yolov8.zip` | Match-specific |
| `Z.zip` | Larger football-logo Roboflow export (formerly titled like “logo detector for football”); used in all-datasets merges |

Exact versions, image counts, and Roboflow project links → **tracking spreadsheet** above.

---

## `pre-existing-logos/`

**What:** Pre-existing / third-party Roboflow logo & sponsor datasets we did **not** label from scratch for a specific match. Used to grow the “all datasets” detector train and for broader logo variety.

**Where they come from:** Public or shared Roboflow projects (generic logo / sponsor detection), downloaded as YOLOv8 zips.

**Typical use:**

- Merged into the larger 1-class logo detector runs (`all-datasets` style) alongside `custom-matches/`  
- Optional extra data for one-shot multi-class experiments (after class-name harmonization)

**Files currently expected here:**

| Zip | Notes |
|-----|--------|
| `Logo Detection.v4i.yolov8.zip` | Pre-existing logo detection project |
| `Sponsor detector.v2i.yolov8.zip` | Pre-existing sponsor / logo detection project |

Details and provenance → **tracking spreadsheet**.

---

## How notebooks consume these

| Notebook | Reads from |
|----------|------------|
| `Logo_Detector_Train_Colab.ipynb` | Upload zips from `custom-matches/` (± `pre-existing-logos/` for all-datasets) |
| `OneShot_MultiClass_Detector_Colab.ipynb` | Same Roboflow zips, **without** collapsing brands to `logo` |
| `OWL_Match_Labeler_Colab.ipynb` | Produces new labels that get exported to Roboflow → land back in `custom-matches/` |
| `Player_Detector_Train_Colab.ipynb` | Roboflow `soccer-iqjx5` v2 (not stored under these two folders) |
| `Logo_Classifier_Train_Colab.ipynb` | Separate classification image set (not these YOLO detection zips) |

Local alternate train:

```bash
python scripts/train_and_render_brand_logos.py train \
  --data datasets/custom-matches/SomeMatch.v1i.yolov8.zip \
  --epochs 50 --name my_run
```

---

## Git note

`.zip` files under `datasets/` are **ignored** by git. Clone the repo, download the zips from Roboflow (see the spreadsheet), and place them into `custom-matches/` or `pre-existing-logos/` as listed above.
