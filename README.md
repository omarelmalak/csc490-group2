# Jersey logo pipeline (final)

Detect → player containment → Doctor classify → presence scores.

```
.
├── scripts/          pipeline runners
├── notebooks/        Colab logo-detector training
├── weights/          logo YOLO, player YOLO, ResNet Doctor
├── videos/           put match MP4s here (gitignored)
├── datasets/         Roboflow zips / train sets (gitignored)
├── outputs/          rendered videos + score charts
└── run_pipeline.sh
```

## File guide

| Path | What it does |
|------|----------------|
| `run_pipeline.sh` | Wrapper: wires default video/weights into the full pipeline |
| `scripts/render_detect_classify_presence.py` | Full detect → contain → Doctor → presence video + score artifacts |
| `scripts/train_and_render_brand_logos.py` | Alternate path: train/render **multi-class** brand YOLO (no Doctor) |
| `notebooks/Logo_Detector_Train_Colab.ipynb` | Colab train for 1-class `logo_detector.pt` (incremental datasets + metric tracking) |
| `notebooks/Doctor_ResNet50_Train_Colab.ipynb` | Colab train for Doctor (`resnet50_doctor_v2.pth`) — from `Untitled10_v3` |
| `weights/` | Checkpoints (see `weights/README.md`) |

Each script/shell/notebook has a header comment with **inputs, outputs, and examples**.

## Weights

| File | Role |
|------|------|
| `weights/logo_detector.pt` | 1-class logo YOLO |
| `weights/player_detector.pt` | Player YOLO (containment) |
| `weights/resnet50_doctor_v2.pth` | Brand classifier |

## Run

```bash
# copy a match into videos/, then:
./run_pipeline.sh --start-minute 0 --end-minute 10
```

Outputs land in `outputs/atletico_pipeline_presence/`.

### Presence score

`presence = det_conf × cls_conf × size × clarity × margin`

- **size** — relative box area  
- **clarity** — Laplacian sharpness of the crop  
- **margin** — Doctor top-1 vs top-2 gap  
