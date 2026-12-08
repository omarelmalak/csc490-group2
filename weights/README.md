# Weights

Binary model checkpoints used by the pipeline. (This README documents them;
the `.pt` / `.pth` files themselves cannot hold source comments.)

| File | Role | Used by |
|------|------|---------|
| `logo_detector.pt` | 1-class YOLOv8 logo detector (`nc=1`, label `logo`) | `run_pipeline.sh`, `render_detect_classify_presence.py` |
| `player_detector.pt` | Player YOLO for containment (Roboflow `soccer-iqjx5` v2) | same |
| `logo_classifier.pth` | logo_classifier (ResNet-50; large brand vocab, temperature + other-class) | same |
| `logo_detector_9_datasets.pt` | Optional 1-class checkpoint from the 9 match-dataset baseline | Swap via `--logo-weights` |
| `logo_detector_all_datasets.pt` | Optional 1-class checkpoint from the larger merged train set | Swap via `--logo-weights` |

See the root [`README.md`](../README.md) for full pipeline / training docs.

## Inputs / outputs at inference

- **Logo / player YOLO:** frame image in → boxes `(xyxy, conf, cls)` out.
- **logo_classifier:** logo crop (224×224, ImageNet-normalized) in → softmax over brand vocab out.

## Retrain

- **Logo detector:** `notebooks/Logo_Detector_Train_Colab.ipynb` → replace `logo_detector.pt` with new `best.pt`.
- **One-shot multi-class:** `notebooks/OneShot_MultiClass_Detector_Colab.ipynb` → alternate detect+classify YOLO (not used by the default presence pipeline).
- **Player detector:** `notebooks/Player_Detector_Train_Colab.ipynb` → replace `player_detector.pt` with new `best.pt`.
- **logo_classifier:** `notebooks/Logo_Classifier_Train_Colab.ipynb` → replace `logo_classifier.pth`.
