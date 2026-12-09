# Weights

Binary model checkpoints used by the pipeline. (This README documents them;
the `.pt` / `.pth` files themselves cannot hold source comments.)

| File | Role | Used by |
|------|------|---------|
| `logo_detector_9_datasets.pt` | 1-class YOLOv8 logo detector trained on the 9 match-dataset baseline | **Default** in `run_pipeline.sh` |
| `logo_detector_all_datasets.pt` | 1-class logo YOLO from the larger merged train set | `--logo-weights` swap |
| `logo_detector.pt` | Older 1-class logo YOLO | Legacy / optional |
| `player_detector.pt` | Player YOLO for containment (Roboflow `soccer-iqjx5` v2) | **Default** in `run_pipeline.sh` |
| `logo_classifier_final.pth` | Current ResNet-50 logo_classifier (large brand vocab, temperature + other-class) | **Default** in `run_pipeline.sh` (Git LFS) |
| `logo_classifier.pth` | Older logo_classifier checkpoint | Legacy / optional (Git LFS) |

See the root [`README.md`](../README.md) and [`results/README.md`](../results/README.md) for pipeline / figure docs.

## Inputs / outputs at inference

- **Logo / player YOLO:** frame → boxes `(xyxy, conf, cls)`.
- **logo_classifier:** 224×224 ImageNet-normalized crop → softmax over brand vocab.

## Retrain

- **Logo detector:** `notebooks/Logo_Detector_Train_Colab.ipynb` → replace `logo_detector_9_datasets.pt` or `logo_detector_all_datasets.pt` with new `best.pt`.
- **Player detector:** `notebooks/Player_Detector_Train_Colab.ipynb` → replace `player_detector.pt`.
- **logo_classifier:** `notebooks/Logo_Classifier_Train_Colab.ipynb` → replace `logo_classifier_final.pth`.
- **One-shot multi-class:** `notebooks/OneShot_MultiClass_Detector_Colab.ipynb` → alternate detect+classify YOLO (not used by the default presence pipeline).
