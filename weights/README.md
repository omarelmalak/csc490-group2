# Weights

Binary model checkpoints used by the pipeline. (This README documents them;
the `.pt` / `.pth` files themselves cannot hold source comments.)

| File | Role | Used by |
|------|------|---------|
| `logo_detector.pt` | 1-class YOLOv8 logo detector (`nc=1`, label `logo`) | `run_pipeline.sh`, `render_detect_classify_presence.py` |
| `player_detector.pt` | Player YOLO for containment filtering | same |
| `resnet50_doctor_v2.pth` | ResNet-50 brand classifier (~4903 classes, temperature + other-class) | same |

## Inputs / outputs at inference

- **Logo / player YOLO:** frame image in → boxes `(xyxy, conf, cls)` out.
- **Doctor:** logo crop (224×224, ImageNet-normalized) in → softmax over brand vocab out.

## Retrain

- **Logo detector:** `notebooks/Logo_Detector_Train_Colab.ipynb` → replace `logo_detector.pt` with new `best.pt`.
- **Doctor classifier:** `notebooks/Doctor_ResNet50_Train_Colab.ipynb` (from `Untitled10_v3`) → replace `resnet50_doctor_v2.pth`.
