# Jersey logo pipeline (final)

Detect → player containment → logo_classifier → presence scores.

```
.
├── scripts/          pipeline runners
├── notebooks/        Colab trainers (1-class detector, oneshot multi-class, classifier, player, OWL)
├── weights/          logo YOLO, player YOLO, logo_classifier
├── videos/           put match MP4s here (gitignored)
├── datasets/         Roboflow zips / train sets (gitignored)
├── outputs/          rendered videos + score charts
└── run_pipeline.sh
```

## File guide

| Path | What it does |
|------|----------------|
| `run_pipeline.sh` | Wrapper: wires default video/weights into the full pipeline |
| `scripts/render_detect_classify_presence.py` | Full detect → contain → logo_classifier → presence video + score artifacts |
| `scripts/match_brands.py` | Wikipedia kit/sponsor scrape → match brand list (inference prior only) |
| `scripts/train_and_render_brand_logos.py` | Alternate path: train/render **multi-class** brand YOLO (no logo_classifier) |
| `notebooks/Logo_Detector_Train_Colab.ipynb` | Colab train for 1-class `logo_detector.pt` (incremental datasets + metric tracking) |
| `notebooks/OneShot_MultiClass_Detector_Colab.ipynb` | Colab one-shot multi-class YOLO (detect + brand classify) with localization vs classification metrics |
| `notebooks/Logo_Classifier_Train_Colab.ipynb` | Colab train for logo_classifier only (`logo_classifier.pth`; no YOLO/detector) |
| `notebooks/Player_Detector_Train_Colab.ipynb` | Colab train for `player_detector.pt` on Roboflow `soccer-iqjx5` v2 |
| `notebooks/OWL_Match_Labeler_Colab.ipynb` | Per-match OWLv2 few-shot labeling → YOLO export for detector data |
| `weights/` | Checkpoints (see `weights/README.md`) |

Each script/shell/notebook has a header comment with **inputs, outputs, and examples**.

## Weights

| File | Role |
|------|------|
| `weights/logo_detector.pt` | 1-class logo YOLO |
| `weights/player_detector.pt` | Player YOLO (containment) |
| `weights/logo_classifier.pth` | logo_classifier |

## Run

```bash
# copy a match into videos/, then:
./run_pipeline.sh --start-minute 0 --end-minute 10

# Restrict logo_classifier to Wikipedia sponsors for that match (inference only):
./run_pipeline.sh --start-minute 0 --end-minute 10 \
  --clubs "Atlético Madrid" "Real Madrid CF" --match-season 2023-24 \
  --extra-brands "ea sports"
```

Outputs land in `outputs/atletico_pipeline_presence/`.
Match-brand restriction is **not** part of training — keep `Logo_Classifier_Train_Colab.ipynb`
on the full vocabulary; `--clubs` only masks logits at video time.

### Presence score

`presence = det_conf × cls_conf × size × clarity × margin`

- **size** — relative box area  
- **clarity** — Laplacian sharpness of the crop  
- **margin** — logo_classifier top-1 vs top-2 gap  
