#!/usr/bin/env python3
"""Train or render a **multi-class** brand-logo YOLO (detect + brand ID in one head).

What it does
------------
Two subcommands:

- ``train`` — Fine-tune YOLOv8 on a Roboflow YOLOv8 export (folder with
  ``data.yaml``, or a ``.zip``). Writes Ultralytics runs under ``outputs/runs/``.
- ``video`` — Run a trained multi-class weights file on a match clip and draw
  class-labeled boxes (optional player-containment / skip-wide filters).

This is **not** the class-agnostic ``logo`` detector + logo_classifier path used by
``render_detect_classify_presence.py``. Use this when you want one YOLO that both
finds logos and names the brand (e.g. Hyundai / Emirates as separate classes).

Inputs
------
train:
  --data            Dataset folder or Roboflow ``.zip`` (must contain data.yaml)
  --epochs, --batch, --imgsz, --model, --name, --project, --device, ...
  --export-weights  Optional path to copy ``best.pt`` after training

video:
  --weights         Trained multi-class YOLO ``.pt``
  --video           Match MP4
  --out             Output annotated MP4 path
  --start-minute / --end-minute
  --conf, --iou, --imgsz, --device
  --require-player / --player-weights / --contain-thr   Optional containment
  --skip-wide       Optional wide-shot filter

Outputs
-------
train:
  outputs/runs/<name>/weights/best.pt   Trained detector
  outputs/runs/<name>/results.csv       Train metrics
  (plus Ultralytics plots under the run folder)

video:
  --out MP4                             Boxes labeled with class name + conf
  Sibling ``.json`` summary next to --out when written by the renderer

Examples
--------
# Train on a Roboflow YOLOv8 export
python scripts/train_and_render_brand_logos.py train \\
  --data datasets/Logo_Detector.v1i.yolov8.zip \\
  --epochs 50 --name atletico_brands

# Render minutes 70–72 of a match
python scripts/train_and_render_brand_logos.py video \\
  --weights outputs/runs/atletico_brands/weights/best.pt \\
  --video videos/athletico_real_2023.mp4 \\
  --start-minute 70 --end-minute 72 \\
  --out outputs/preds_70_72.mp4 \\
  --require-player --player-weights weights/player_detector.pt --skip-wide
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import zipfile
from pathlib import Path

import cv2
import torch
import yaml
from ultralytics import YOLO

# Repo root = parent of scripts/
_ROOT = Path(__file__).resolve().parent.parent
YOLO_RUNS_DIR = _ROOT / "outputs" / "runs"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def default_device() -> str:
    if torch.cuda.is_available():
        return "0"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ---------------------------------------------------------------------------
# Dataset prep
# ---------------------------------------------------------------------------

def unzip_if_needed(data: Path, work_dir: Path) -> Path:
    """Return dataset root containing data.yaml (unzip .zip into work_dir if needed)."""
    data = data.expanduser().resolve()
    if data.is_file() and data.suffix.lower() == ".zip":
        dest = work_dir / data.stem.replace(" ", "_")
        if dest.exists():
            shutil.rmtree(dest)
        dest.mkdir(parents=True, exist_ok=True)
        print(f"Unzipping {data} → {dest}")
        with zipfile.ZipFile(data, "r") as zf:
            zf.extractall(dest)
        # Roboflow zips often put data.yaml at top level of extract
        yaml_hits = list(dest.rglob("data.yaml"))
        if not yaml_hits:
            raise FileNotFoundError(f"No data.yaml inside zip {data}")
        return yaml_hits[0].parent
    if data.is_dir():
        if (data / "data.yaml").exists():
            return data
        yaml_hits = list(data.rglob("data.yaml"))
        if yaml_hits:
            return yaml_hits[0].parent
        raise FileNotFoundError(f"No data.yaml under {data}")
    raise FileNotFoundError(f"Dataset not found: {data}")


def count_images(split_dir: Path) -> int:
    img = split_dir / "images"
    if not img.is_dir():
        return 0
    return sum(1 for p in img.iterdir() if p.suffix.lower() in IMAGE_EXTS)


def ensure_val_split(root: Path, val_ratio: float = 0.2, seed: int = 42) -> None:
    """If valid/ is empty, move a random slice of train → valid."""
    train_img = root / "train" / "images"
    train_lbl = root / "train" / "labels"
    val_img = root / "valid" / "images"
    val_lbl = root / "valid" / "labels"

    n_train = count_images(root / "train")
    n_val = count_images(root / "valid")
    if n_val > 0 or n_train == 0:
        return

    val_img.mkdir(parents=True, exist_ok=True)
    val_lbl.mkdir(parents=True, exist_ok=True)
    images = sorted(p for p in train_img.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    random.seed(seed)
    n_move = max(1, int(round(val_ratio * len(images))))
    for img in random.sample(images, n_move):
        lbl = train_lbl / f"{img.stem}.txt"
        shutil.move(str(img), str(val_img / img.name))
        if lbl.exists():
            shutil.move(str(lbl), str(val_lbl / lbl.name))
    print(f"Created valid split: moved {n_move} images from train → valid")


def rewrite_data_yaml(root: Path) -> Path:
    """Normalize data.yaml paths to absolute train/valid under root; keep nc/names."""
    yaml_path = root / "data.yaml"
    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    names = raw.get("names")
    if isinstance(names, dict):
        # ultralytics sometimes uses {0: 'a', 1: 'b'}
        names = [names[k] for k in sorted(names, key=lambda x: int(x))]
    nc = int(raw.get("nc") or len(names or []))
    if not names:
        raise ValueError(f"data.yaml at {yaml_path} has no class names")

    ensure_val_split(root)
    payload = {
        "path": str(root.resolve()),
        "train": "train/images",
        "val": "valid/images" if count_images(root / "valid") else "train/images",
        "nc": nc,
        "names": list(names),
    }
    if (root / "test" / "images").is_dir() and count_images(root / "test"):
        payload["test"] = "test/images"

    yaml_path.write_text(yaml.dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(f"data.yaml → {yaml_path}")
    print(f"  nc={nc} names={names}")
    print(f"  train={count_images(root / 'train')}  valid={count_images(root / 'valid')}")
    return yaml_path


# ---------------------------------------------------------------------------
# Train
# ---------------------------------------------------------------------------

def cmd_train(args: argparse.Namespace) -> Path:
    work = Path(args.work_dir).expanduser().resolve()
    work.mkdir(parents=True, exist_ok=True)
    root = unzip_if_needed(Path(args.data), work)
    data_yaml = rewrite_data_yaml(root)

    runs = Path(args.project).expanduser().resolve() if args.project else YOLO_RUNS_DIR
    runs.mkdir(parents=True, exist_ok=True)
    device = args.device or default_device()

    print(f"Training YOLOv8n | epochs={args.epochs} imgsz={args.imgsz} device={device}")
    print(f"  data={data_yaml}")
    print(f"  project={runs} name={args.name}")
    print("  mode=MULTI-CLASS (brand names on boxes — same as predictions/ smoke)")

    model = YOLO(args.model)
    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        project=str(runs),
        name=args.name,
        exist_ok=True,
        patience=args.patience,
        verbose=True,
    )

    best = runs / args.name / "weights" / "best.pt"
    last = runs / args.name / "weights" / "last.pt"
    if not best.exists():
        raise FileNotFoundError(f"Training finished but missing {best}")

    if args.export_weights:
        dest = Path(args.export_weights).expanduser().resolve()
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best, dest)
        print(f"Copied best → {dest}")

    meta = {
        "best": str(best),
        "last": str(last),
        "data_yaml": str(data_yaml),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "name": args.name,
        "mode": "multiclass_brand_detector",
        "note": (
            "Brand labels on boxes come from YOLO class names. "
            "This is NOT class-agnostic logo + ResNet classification."
        ),
    }
    meta_path = runs / args.name / "train_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))
    return best


# ---------------------------------------------------------------------------
# Video render (full fps, every frame in [start, end) minutes)
# ---------------------------------------------------------------------------

def _xyxy_area(box) -> float:
    return max(0.0, float(box[2] - box[0])) * max(0.0, float(box[3] - box[1]))


def _expand_box(box, pad: float, w: int, h: int):
    import numpy as np

    x1, y1, x2, y2 = map(float, box)
    bw, bh = x2 - x1, y2 - y1
    x1 = max(0.0, x1 - pad * bw)
    y1 = max(0.0, y1 - pad * bh)
    x2 = min(w - 1.0, x2 + pad * bw)
    y2 = min(h - 1.0, y2 + pad * bh)
    return np.array([x1, y1, x2, y2], dtype=np.float32)


def _containment_ratio(inner, outer) -> float:
    ix1 = max(inner[0], outer[0])
    iy1 = max(inner[1], outer[1])
    ix2 = min(inner[2], outer[2])
    iy2 = min(inner[3], outer[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area = _xyxy_area(inner)
    return float(inter / area) if area > 1e-6 else 0.0


def _logo_on_player(logo_box, players_e, contain_thr: float) -> bool:
    for pe in players_e:
        if _containment_ratio(logo_box, pe) >= contain_thr:
            return True
    if len(players_e):
        cx = (logo_box[0] + logo_box[2]) / 2.0
        cy = (logo_box[1] + logo_box[3]) / 2.0
        for pe in players_e:
            if pe[0] <= cx <= pe[2] and pe[1] <= cy <= pe[3]:
                return True
    return False


def green_ratio(frame_bgr) -> float:
    import numpy as np

    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([35, 40, 40]), np.array([85, 255, 255]))
    return float(cv2.countNonZero(mask)) / float(frame_bgr.shape[0] * frame_bgr.shape[1])


def filter_and_draw(
    frame_bgr,
    logo_result,
    names: dict,
    conf: float,
    max_box_area: float,
    player_boxes,
    require_player: bool,
    contain_thr: float,
    player_pad: float,
    draw_players: bool = True,
) -> tuple:
    """Apply conf / max-area / player-containment filters, then draw. Returns (bgr, n_logos)."""
    out = frame_bgr.copy()
    h, w = frame_bgr.shape[:2]
    frame_area = float(w * h)
    players_e = [_expand_box(p, player_pad, w, h) for p in player_boxes] if require_player else []

    # Player boxes first (under logos)
    if draw_players and len(player_boxes):
        for p in player_boxes:
            x1, y1, x2, y2 = map(int, p.tolist())
            cv2.rectangle(out, (x1, y1), (x2, y2), (255, 128, 0), 2)  # BGR orange-blue
            cv2.putText(
                out, "player", (x1, max(14, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 128, 0), 1, cv2.LINE_AA,
            )

    n = 0
    if logo_result.boxes is None or len(logo_result.boxes) == 0:
        return out, 0

    for box in logo_result.boxes:
        c = float(box.conf[0])
        if c < conf:
            continue
        xyxy = box.xyxy[0].cpu().numpy()
        area_frac = _xyxy_area(xyxy) / frame_area
        if area_frac > max_box_area:
            continue
        if require_player and not _logo_on_player(xyxy, players_e, contain_thr):
            continue

        cls_id = int(box.cls[0])
        x1, y1, x2, y2 = map(int, xyxy.tolist())
        label = f"{names.get(cls_id, cls_id)} {c:.2f}"
        color = (0, 255, 0)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        tw = max(12, y1 - 4)
        cv2.putText(out, label, (x1, tw), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        n += 1
    return out, n


def cmd_video(args: argparse.Namespace) -> Path:
    import numpy as np

    weights = Path(args.weights).expanduser().resolve()
    video = Path(args.video).expanduser().resolve()
    out = Path(args.out).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    if not weights.is_file():
        raise FileNotFoundError(weights)
    if not video.is_file():
        raise FileNotFoundError(video)

    device = args.device or default_device()
    model = YOLO(str(weights))
    names = model.names if isinstance(model.names, dict) else {i: n for i, n in enumerate(model.names)}

    player_model = None
    if args.player_weights:
        pw = Path(args.player_weights).expanduser().resolve()
        if not pw.is_file():
            raise FileNotFoundError(pw)
        player_model = YOLO(str(pw))

    require_player = bool(args.require_player)
    if require_player and player_model is None:
        raise ValueError("--require-player needs --player-weights")

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_min = total / (fps * 60.0)

    start_m = float(args.start_minute)
    end_m = float(args.end_minute)
    if end_m <= start_m:
        raise ValueError("--end-minute must be > --start-minute")
    if start_m < 0 or start_m >= duration_min:
        raise ValueError(f"--start-minute {start_m} outside video ({duration_min:.2f} min)")
    end_m = min(end_m, duration_min)

    start_f = int(start_m * 60.0 * fps)
    end_f = int(end_m * 60.0 * fps)
    n_frames = max(0, end_f - start_f)

    fourcc = cv2.VideoWriter_fourcc(*args.fourcc)
    writer = cv2.VideoWriter(str(out), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter for {out} (try --fourcc avc1 or mp4v)")

    print(
        f"Rendering {video.name} @ {fps:.2f} fps | {width}x{height}\n"
        f"  window: {start_m:.2f}–{end_m:.2f} min  frames {start_f}..{end_f} ({n_frames})\n"
        f"  weights={weights}\n"
        f"  conf={args.conf} max_box_area={args.max_box_area}\n"
        f"  require_player={require_player} skip_wide={args.skip_wide} "
        f"(green>{args.green_ratio_wide} → no dets, frame still written)\n"
        f"  device={device}\n"
        f"  out={out}"
    )

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
    idx = start_f
    n_written = 0
    n_with_det = 0
    n_boxes = 0
    n_skipped_wide = 0

    while idx < end_f:
        ret, frame = cap.read()
        if not ret:
            print(f"Stream ended early at frame {idx}")
            break

        is_wide = False
        if args.skip_wide:
            is_wide = green_ratio(frame) > args.green_ratio_wide

        if is_wide:
            annotated = frame
            nb = 0
            n_skipped_wide += 1
        else:
            results = model.predict(
                source=frame,
                conf=args.conf,
                iou=args.iou,
                agnostic_nms=args.agnostic_nms,
                imgsz=args.imgsz,
                device=device,
                verbose=False,
            )
            player_boxes = np.zeros((0, 4), dtype=np.float32)
            if require_player and player_model is not None:
                pr = player_model.predict(
                    source=frame,
                    conf=args.player_conf,
                    imgsz=args.imgsz,
                    device=device,
                    verbose=False,
                )[0]
                if pr.boxes is not None and len(pr.boxes):
                    player_boxes = pr.boxes.xyxy.cpu().numpy()

            annotated, nb = filter_and_draw(
                frame,
                results[0],
                names,
                conf=args.conf,
                max_box_area=args.max_box_area,
                player_boxes=player_boxes,
                require_player=require_player,
                contain_thr=args.contain_thr,
                player_pad=args.player_pad,
                draw_players=args.draw_players,
            )

        writer.write(annotated)
        n_written += 1
        n_boxes += nb
        if nb:
            n_with_det += 1

        if n_written % 100 == 0 or idx + 1 == end_f:
            print(
                f"  {n_written}/{n_frames} | with_det={n_with_det} | boxes={n_boxes} | "
                f"wide_passthrough={n_skipped_wide}",
                flush=True,
            )
        idx += 1

    cap.release()
    writer.release()

    summary = {
        "video": str(video),
        "weights": str(weights),
        "out": str(out),
        "fps": fps,
        "start_minute": start_m,
        "end_minute": end_m,
        "frames_written": n_written,
        "frames_with_detection": n_with_det,
        "total_boxes": n_boxes,
        "wide_passthrough_frames": n_skipped_wide,
        "conf": args.conf,
        "max_box_area": args.max_box_area,
        "require_player": require_player,
        "skip_wide": args.skip_wide,
        "green_ratio_wide": args.green_ratio_wide,
        "player_weights": str(args.player_weights) if args.player_weights else None,
        "classes": names,
        "mode": "full_framerate_filtered",
    }
    summary_path = out.with_suffix(".json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Wrote video → {out}")
    print(f"Wrote summary → {summary_path}")
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Train multi-class brand-logo YOLO (boxes labeled by brand) "
            "and/or render full-framerate prediction video on a match MP4."
        )
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="Dataset → best.pt (multi-class brand detector)")
    t.add_argument("--data", type=Path, required=True, help="YOLOv8 dataset folder or Roboflow .zip")
    t.add_argument("--work-dir", type=Path, default=YOLO_RUNS_DIR.parent / "brand_datasets")
    t.add_argument("--project", type=Path, default=None, help="Ultralytics runs root (default: YOLO_RUNS_DIR)")
    t.add_argument("--name", default="brand_logo_detector")
    t.add_argument("--model", default="yolov8n.pt")
    t.add_argument("--epochs", type=int, default=50)
    t.add_argument("--imgsz", type=int, default=640)
    t.add_argument("--batch", type=int, default=8)
    t.add_argument("--patience", type=int, default=30)
    t.add_argument("--device", default=None)
    t.add_argument("--export-weights", type=Path, default=None, help="Optional copy of best.pt")

    v = sub.add_parser("video", help="Weights + MP4 → annotated video for minute [start, end)")
    v.add_argument("--weights", type=Path, required=True)
    v.add_argument("--video", type=Path, required=True)
    v.add_argument("--out", type=Path, required=True)
    v.add_argument("--start-minute", type=float, required=True)
    v.add_argument("--end-minute", type=float, required=True)
    v.add_argument("--conf", type=float, default=0.25)
    v.add_argument("--iou", type=float, default=0.45)
    v.add_argument("--agnostic-nms", action="store_true", help="Suppress overlapping boxes across classes")
    v.add_argument("--imgsz", type=int, default=640)
    v.add_argument("--device", default=None)
    v.add_argument("--fourcc", default="mp4v", help="FourCC for VideoWriter (mp4v, avc1, XVID)")
    v.add_argument(
        "--max-box-area",
        type=float,
        default=1.0,
        help="Drop boxes larger than this fraction of the frame (e.g. 0.08 kills player-sized FPs)",
    )
    v.add_argument("--player-weights", type=Path, default=None, help="YOLO player detector for containment")
    v.add_argument("--require-player", action="store_true", help="Keep only logo boxes on/inside a player")
    v.add_argument("--player-conf", type=float, default=0.25)
    v.add_argument("--contain-thr", type=float, default=0.40)
    v.add_argument("--player-pad", type=float, default=0.10)
    v.add_argument(
        "--skip-wide",
        action="store_true",
        help="On wide shots (grass heuristic) write the frame with no logo boxes",
    )
    v.add_argument("--green-ratio-wide", type=float, default=0.40)
    v.add_argument(
        "--draw-players",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Draw player boxes (use --no-draw-players to hide them; containment still applies)",
    )

    return p


def main() -> None:
    args = build_parser().parse_args()
    if args.cmd == "train":
        cmd_train(args)
    elif args.cmd == "video":
        cmd_video(args)
    else:
        raise SystemExit(f"Unknown command: {args.cmd}")


if __name__ == "__main__":
    main()
