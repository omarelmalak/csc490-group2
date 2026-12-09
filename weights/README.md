# Weights

Binary model checkpoints used by the pipeline. (This README documents them;
the `.pt` / `.pth` files themselves cannot hold source comments.)

| File | Role | Used by |
|------|------|---------|
| `logo_detector.pt` | Older 1-class logo YOLO | Optional / legacy |
| `logo_detector_9_datasets.pt` | 1-class logo YOLO (9 match-dataset baseline) | Default in `run_pipeline.sh` |
| `logo_detector_all_datasets.pt` | 1-class logo YOLO (larger merged train set) | Swap via `--logo-weights` |
| `player_detector.pt` | Player YOLO for containment (Roboflow `soccer-iqjx5` v2) | Default in `run_pipeline.sh` |
| `logo_classifier.pth` | Older logo_classifier checkpoint | Optional / legacy |
| `logo_classifier_final.pth` | Current ResNet-50 logo_classifier | Default in `run_pipeline.sh` |

See the root [`README.md`](../README.md) for full pipeline / training docs.

## Inputs / outputs at inference

- **Logo / player YOLO:** frame image in → boxes `(xyxy, conf, cls)` out.
- **logo_classifier:** logo crop (224×224, ImageNet-normalized) in → softmax over brand vocab out.

## Retrain

- **Logo detector:** `notebooks/Logo_Detector_Train_Colab.ipynb` → replace `logo_detector.pt` with new `best.pt`.
- **One-shot multi-class:** `notebooks/OneShot_MultiClass_Detector_Colab.ipynb` → alternate detect+classify YOLO (not used by the default presence pipeline).
- **Player detector:** `notebooks/Player_Detector_Train_Colab.ipynb` → replace `player_detector.pt` with new `best.pt`.
- **logo_classifier:** `notebooks/Logo_Classifier_Train_Colab.ipynb` → replace `logo_classifier_final.pth` (or legacy `logo_classifier.pth`).
