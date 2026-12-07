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
