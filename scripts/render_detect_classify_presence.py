#!/usr/bin/env python3
"""Full match-video pipeline: logo detect → player contain → logo_classifier → presence.

What it does
------------
1. Run player YOLO and 1-class logo YOLO on each frame.
2. Keep logo boxes that sit on/inside a player (containment) and pass filters
   (conf, max area, optional skip-wide grass heuristic).
3. Crop each kept box and classify brand with logo_classifier (`logo_classifier.pth`).
   Optional: scrape Wikipedia match sponsors and **restrict softmax** to that subset
   (inference prior only — does not change training).
4. Draw labeled boxes on an output MP4 and compute a **presence score** per hit.

Presence score (per logo hit)
-----------------------------
presence = det_conf × cls_conf × size × clarity × margin

- det_conf: YOLO logo confidence
- cls_conf: logo_classifier top-1 softmax (temperature-scaled; halved if ``unknown``)
- size:     clip(sqrt(area_frac / 0.015), 0.1, 1.0)  — larger logos weigh more
- clarity:  clip(LaplacianVar(crop) / 250, 0.1, 1.0) — sharper crops weigh more
- margin:   clip((p1-p2)/0.3, 0.1, 1.0) — top1−top2 gap; ambiguous IDs down-weighted

Per-brand avg_presence = mean(presence) over that brand's hits.
Also reports sum/count and a hit-weighted overall average.

Inputs
------
--video            Match MP4
--logo-weights     1-class logo YOLO (.pt), e.g. weights/logo_detector.pt
--player-weights   Player YOLO (.pt), e.g. weights/player_detector.pt
--logo-classifier-weights   logo_classifier checkpoint (.pth)
--out-dir          Directory for video + score artifacts
--clubs / --match-season / --extra-brands / --manual-brands
                   Optional Wikipedia match-brand subset (see match_brands.py)
--start-minute / --end-minute   Clip window (default 0–10)
--logo-conf, --player-conf, --cls-conf-min, --max-box-area, --contain-thr
--skip-wide        Drop frames that look like wide grass shots

Outputs (written under --out-dir)
---------------------------------
*.mp4                      Annotated detect+classify video
logo_classes_montage.jpg   Top crops per brand by presence
presence_scores_chart.jpg  Bar chart of avg presence by brand
presence_by_brand.csv      Per-brand count / avg / sum / max
presence_summary.json      Full run metadata + formula + brands
hits.csv                   Per-detection rows
README_presence.txt        Human-readable summary

Example
-------
python scripts/render_detect_classify_presence.py \\
  --video videos/athletico_real_2023.mp4 \\
  --logo-weights weights/logo_detector.pt \\
  --player-weights weights/player_detector.pt \\
  --logo-classifier-weights weights/logo_classifier.pth \\
  --out-dir outputs/atletico_pipeline_presence \\
  --clubs "Atlético Madrid" "Real Madrid CF" --match-season 2023-24 \\
  --extra-brands "ea sports" \\
  --start-minute 0 --end-minute 10 \\
  --logo-conf 0.45 --max-box-area 0.25 --skip-wide

# Or use the wrapper:
./run_pipeline.sh --start-minute 0 --end-minute 10
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from torchvision.models import resnet50
from ultralytics import YOLO

_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from match_brands import (  # noqa: E402
    resolve_allowed_class_ids,
    save_brands_json,
    scrape_match_sponsors,
)


def device_str() -> str:
    if torch.cuda.is_available():
        return "cuda:0"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def xyxy_area(box) -> float:
    return max(0.0, float(box[2] - box[0])) * max(0.0, float(box[3] - box[1]))


def expand_box(box, pad, w, h):
    x1, y1, x2, y2 = map(float, box)
    bw, bh = x2 - x1, y2 - y1
    return np.array(
        [
            max(0.0, x1 - pad * bw),
            max(0.0, y1 - pad * bh),
            min(w - 1.0, x2 + pad * bw),
            min(h - 1.0, y2 + pad * bh),
        ],
        dtype=np.float32,
    )


def containment_ok(inner, outer, thr: float) -> bool:
    ix1, iy1 = max(inner[0], outer[0]), max(inner[1], outer[1])
    ix2, iy2 = min(inner[2], outer[2]), min(inner[3], outer[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    a = xyxy_area(inner)
    if a > 1e-6 and inter / a >= thr:
        return True
    cx, cy = (inner[0] + inner[2]) / 2, (inner[1] + inner[3]) / 2
    return outer[0] <= cx <= outer[2] and outer[1] <= cy <= outer[3]


def green_ratio(bgr) -> float:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([35, 40, 40]), np.array([85, 255, 255]))
    return float(cv2.countNonZero(mask)) / float(bgr.shape[0] * bgr.shape[1])


def crop_clarity(gray_crop) -> float:
    if gray_crop.size < 16:
        return 0.0
    return float(cv2.Laplacian(gray_crop, cv2.CV_64F).var())


def presence_components(det_conf, cls_conf, area_frac, clarity, margin) -> dict:
    size = float(np.clip(math.sqrt(max(area_frac, 1e-8) / 0.015), 0.1, 1.0))
    clarity_f = float(np.clip(clarity / 250.0, 0.1, 1.0))
    margin_f = float(np.clip(margin / 0.30, 0.1, 1.0))
    score = float(det_conf) * float(cls_conf) * size * clarity_f * margin_f
    return {
        "det_conf": float(det_conf),
        "cls_conf": float(cls_conf),
        "size": size,
        "clarity": clarity_f,
        "margin": margin_f,
        "presence": score,
        "area_frac": float(area_frac),
        "laplacian": float(clarity),
    }


def load_logo_classifier(path: Path, device: str):
    try:
        ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(str(path), map_location="cpu")
    idx_to_class = {int(k): v for k, v in ckpt["idx_to_class"].items()}
    temperature = float(ckpt.get("temperature", 1.0))
    other_key = ckpt.get("other_key", "zzz-other-class")
    model = resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(idx_to_class))
    model.load_state_dict(ckpt["model_state"])
    model = model.to(device).eval()
    preprocess = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    return model, idx_to_class, temperature, other_key, preprocess


def color_for(name: str):
    h = abs(hash(name)) % 180
    hsv = np.uint8([[[h, 200, 255]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def make_brand_montage(by_brand_crops: dict, out_path: Path, max_brands: int = 12, per_brand: int = 6):
    """Grid: each row = brand, cells = top-presence crops."""
    ranked = sorted(
        by_brand_crops.items(),
        key=lambda kv: sum(c["presence"] for c in kv[1]) / max(1, len(kv[1])),
        reverse=True,
    )[:max_brands]
    if not ranked:
        return

    cell = 96
    label_h = 28
    rows = []
    for brand, crops in ranked:
        crops = sorted(crops, key=lambda c: c["presence"], reverse=True)[:per_brand]
        cells = []
        # brand label strip
        lab = np.zeros((cell, 160, 3), dtype=np.uint8)
        cv2.putText(lab, brand[:18], (6, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(
            lab,
            f"n={len(by_brand_crops[brand])}  avg={sum(c['presence'] for c in by_brand_crops[brand])/len(by_brand_crops[brand]):.3f}",
            (6, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (180, 180, 180),
            1,
        )
        cells.append(lab)
        for c in crops:
            im = c["bgr"]
            im = cv2.resize(im, (cell, cell), interpolation=cv2.INTER_AREA)
            # presence badge
            cv2.putText(
                im, f"{c['presence']:.2f}", (4, cell - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1,
            )
            cells.append(im)
        while len(cells) < per_brand + 1:
            cells.append(np.zeros((cell, cell, 3), dtype=np.uint8))
        rows.append(np.hstack(cells))
    sheet = np.vstack(rows)
    # title bar
    title = np.zeros((label_h, sheet.shape[1], 3), dtype=np.uint8)
    cv2.putText(
        title, "Logo classes — top crops by presence score",
        (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1,
    )
    cv2.imwrite(str(out_path), np.vstack([title, sheet]))


def make_presence_chart(brand_stats: list, out_path: Path):
    """Simple OpenCV bar chart of avg presence by brand."""
    if not brand_stats:
        return
    top = brand_stats[:12]
    W, H = 900, 60 + 36 * len(top)
    img = np.ones((H, W, 3), dtype=np.uint8) * 245
    cv2.putText(img, "Brand presence scores (avg per detection)", (16, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2)
    max_p = max(b["avg_presence"] for b in top) or 1.0
    bar_x0, bar_w = 220, 520
    for i, b in enumerate(top):
        y = 50 + i * 36
        cv2.putText(img, b["brand"][:24], (12, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 30, 30), 1)
        bw = int(bar_w * (b["avg_presence"] / max_p))
        color = color_for(b["brand"])
        cv2.rectangle(img, (bar_x0, y), (bar_x0 + bw, y + 22), color, -1)
        cv2.putText(
            img,
            f"{b['avg_presence']:.3f}  (n={b['count']}, sum={b['total_presence']:.2f})",
            (bar_x0 + bw + 8, y + 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (40, 40, 40),
            1,
        )
    cv2.imwrite(str(out_path), img)


def main() -> None:
    p = argparse.ArgumentParser(description="Detect + logo_classifier + presence scores → video")
    p.add_argument("--video", type=Path, required=True)
    p.add_argument("--logo-weights", type=Path, required=True)
    p.add_argument("--player-weights", type=Path, required=True)
    p.add_argument("--logo-classifier-weights", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--start-minute", type=float, default=0.0)
    p.add_argument("--end-minute", type=float, default=10.0)
    p.add_argument("--logo-conf", type=float, default=0.45)
    p.add_argument("--player-conf", type=float, default=0.25)
    p.add_argument("--cls-conf-min", type=float, default=0.12)
    p.add_argument("--max-box-area", type=float, default=0.25)
    p.add_argument("--contain-thr", type=float, default=0.40)
    p.add_argument("--skip-wide", action="store_true")
    p.add_argument("--green-ratio-wide", type=float, default=0.40)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default=None)
    p.add_argument("--fourcc", default="mp4v")
    p.add_argument(
        "--clubs",
        nargs="+",
        default=None,
        help="Wikipedia club titles → scrape season sponsors and restrict classifier",
    )
    p.add_argument("--match-season", default=None, help="e.g. 2023-24 (required with --clubs)")
    p.add_argument("--extra-brands", nargs="*", default=[], help="Always include these brands")
    p.add_argument(
        "--manual-brands",
        nargs="*",
        default=[],
        help="If set, skip Wikipedia and use only this brand list",
    )
    p.add_argument(
        "--match-brands-json",
        type=Path,
        default=None,
        help="Optional precomputed brands JSON from match_brands.py",
    )
    args = p.parse_args()

    device = args.device or device_str()
    yolo_device = "0" if device.startswith("cuda") else device
    out_dir = args.out_dir.expanduser().resolve()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    crops_dir = out_dir / "crops"
    crops_dir.mkdir()

    print(f"device={device}")
    logo_m = YOLO(str(args.logo_weights))
    player_m = YOLO(str(args.player_weights))
    logo_classifier, idx_to_class, temperature, other_key, preprocess = load_logo_classifier(args.logo_classifier_weights, device)
    print(f"logo_classifier classes={len(idx_to_class)} temp={temperature:.3f} other={other_key}")

    # Optional match-brand subset (inference prior — does not retrain)
    allowed_ids: list[int] | None = None
    match_brands: list[dict] = []
    brand_mapping: dict = {}
    if args.match_brands_json and Path(args.match_brands_json).exists():
        payload = json.loads(Path(args.match_brands_json).read_text(encoding="utf-8"))
        match_brands = payload.get("brands") or [{"brand": b, "role": "manual", "source": "json"} for b in payload.get("names", [])]
    elif args.manual_brands:
        match_brands = scrape_match_sponsors([], "", [], args.manual_brands)
    elif args.clubs:
        if not args.match_season:
            raise SystemExit("--match-season is required when using --clubs")
        match_brands = scrape_match_sponsors(
            args.clubs, args.match_season, args.extra_brands, []
        )
    if match_brands:
        allowed_ids, brand_mapping = resolve_allowed_class_ids(
            match_brands, idx_to_class, other_key=other_key
        )
        if not allowed_ids:
            raise SystemExit("Match brands did not map to any logo_classifier classes")
        save_brands_json(match_brands, out_dir / "match_brands.json", brand_mapping)
        print(f"Restricting logo_classifier to {len(allowed_ids)} classes for this match")
        class_mask = torch.full((len(idx_to_class),), -1e9, device=device)
        class_mask[torch.tensor(allowed_ids, device=device)] = 0.0
    else:
        class_mask = None

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    dur_min = total / (fps * 60.0)
    start_m, end_m = args.start_minute, min(args.end_minute, dur_min)
    start_f, end_f = int(start_m * 60 * fps), int(end_m * 60 * fps)
    n_frames = end_f - start_f

    out_video = out_dir / f"{args.video.stem}_{start_m:g}_{end_m:g}min_pipeline.mp4"
    writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*args.fourcc), fps, (W, H))
    if not writer.isOpened():
        raise RuntimeError(f"VideoWriter failed for {out_video}")

    print(
        f"Rendering {args.video.name} {start_m}-{end_m} min @ {fps:.1f}fps | "
        f"frames {start_f}..{end_f} ({n_frames})"
    )

    hits = []  # all detection records
    by_brand_crops = defaultdict(list)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
    idx = start_f
    n_written = n_det_frames = 0

    while idx < end_f:
        ok, frame = cap.read()
        if not ok:
            break

        annotated = frame.copy()
        n_boxes_drawn = 0

        if args.skip_wide and green_ratio(frame) > args.green_ratio_wide:
            writer.write(annotated)
            n_written += 1
            idx += 1
            if n_written % 200 == 0:
                print(f"  {n_written}/{n_frames}", flush=True)
            continue

        lr = logo_m.predict(frame, conf=args.logo_conf, imgsz=args.imgsz, device=yolo_device, verbose=False)[0]
        pr = player_m.predict(frame, conf=args.player_conf, imgsz=args.imgsz, device=yolo_device, verbose=False)[0]
        players = (
            pr.boxes.xyxy.cpu().numpy()
            if pr.boxes is not None and len(pr.boxes)
            else np.zeros((0, 4))
        )
        players_e = [expand_box(p, 0.10, W, H) for p in players]

        if lr.boxes is not None and len(lr.boxes):
            logos = lr.boxes.xyxy.cpu().numpy()
            lconfs = lr.boxes.conf.cpu().numpy()
            frame_area = float(W * H)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            crops_batch = []
            meta = []
            for box, dconf in zip(logos, lconfs):
                area_frac = xyxy_area(box) / frame_area
                if area_frac > args.max_box_area or area_frac < 1e-5:
                    continue
                if not any(containment_ok(box, pe, args.contain_thr) for pe in players_e):
                    continue
                x1, y1, x2, y2 = map(int, box)
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(W, x2), min(H, y2)
                if x2 - x1 < 4 or y2 - y1 < 4:
                    continue
                crop_bgr = frame[y1:y2, x1:x2]
                clarity = crop_clarity(gray[y1:y2, x1:x2])
                crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
                tensor = preprocess(Image.fromarray(crop_rgb))
                crops_batch.append(tensor)
                meta.append((box, float(dconf), area_frac, clarity, crop_bgr, (x1, y1, x2, y2)))

            if crops_batch:
                batch = torch.stack(crops_batch).to(device)
                with torch.no_grad():
                    logits = logo_classifier(batch) / max(temperature, 1e-6)
                    if class_mask is not None:
                        logits = logits + class_mask
                    probs = F.softmax(logits, dim=1)
                    top2 = torch.topk(probs, k=min(2, probs.shape[1]), dim=1)
                for i, (box, dconf, area_frac, clarity, crop_bgr, xy) in enumerate(meta):
                    p1 = float(top2.values[i, 0])
                    p2 = float(top2.values[i, 1]) if top2.values.shape[1] > 1 else 0.0
                    cls_id = int(top2.indices[i, 0])
                    brand = idx_to_class.get(cls_id, f"class_{cls_id}")
                    if brand == other_key or p1 < args.cls_conf_min:
                        brand = "unknown"
                    comps = presence_components(dconf, p1 if brand != "unknown" else p1 * 0.5, area_frac, clarity, p1 - p2)
                    x1, y1, x2, y2 = xy
                    color = color_for(brand)
                    label = f"{brand} {p1:.2f}"
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(
                        annotated, label, (x1, max(14, y1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA,
                    )
                    n_boxes_drawn += 1
                    rec = {
                        "frame_idx": idx,
                        "time_s": idx / fps,
                        "brand": brand,
                        "xyxy": [x1, y1, x2, y2],
                        **comps,
                    }
                    hits.append(rec)
                    if brand != "unknown" and len(by_brand_crops[brand]) < 40:
                        by_brand_crops[brand].append({"presence": comps["presence"], "bgr": crop_bgr.copy()})

        writer.write(annotated)
        n_written += 1
        if n_boxes_drawn:
            n_det_frames += 1
        if n_written % 200 == 0 or idx + 1 == end_f:
            print(f"  {n_written}/{n_frames} | frames_with_brand={n_det_frames} | hits={len(hits)}", flush=True)
        idx += 1

    cap.release()
    writer.release()

    # aggregates
    by_brand = defaultdict(list)
    for h in hits:
        by_brand[h["brand"]].append(h["presence"])

    brand_stats = []
    for brand, scores in by_brand.items():
        brand_stats.append(
            {
                "brand": brand,
                "count": len(scores),
                "avg_presence": float(np.mean(scores)),
                "total_presence": float(np.sum(scores)),
                "max_presence": float(np.max(scores)),
            }
        )
    brand_stats.sort(key=lambda b: b["avg_presence"], reverse=True)

    # overall: mean of brand avgs with enough support
    supported = [b for b in brand_stats if b["brand"] != "unknown" and b["count"] >= 3]
    overall_avg = float(np.mean([b["avg_presence"] for b in supported])) if supported else 0.0
    overall_weighted = (
        float(sum(b["total_presence"] for b in supported) / sum(b["count"] for b in supported))
        if supported else 0.0
    )

    montage_path = out_dir / "logo_classes_montage.jpg"
    chart_path = out_dir / "presence_scores_chart.jpg"
    make_brand_montage({k: v for k, v in by_brand_crops.items() if k != "unknown"}, montage_path)
    make_presence_chart([b for b in brand_stats if b["brand"] != "unknown"], chart_path)

    summary = {
        "video": str(args.video),
        "logo_weights": str(args.logo_weights),
        "player_weights": str(args.player_weights),
        "logo_classifier_weights": str(args.logo_classifier_weights),
        "match_brands": match_brands,
        "match_brand_class_mapping": brand_mapping,
        "restricted_class_ids": allowed_ids,
        "out_video": str(out_video),
        "frames_written": n_written,
        "frames_with_brand_box": n_det_frames,
        "total_hits": len(hits),
        "presence_formula": (
            "presence = det_conf * cls_conf * size * clarity * margin; "
            "size=clip(sqrt(area_frac/0.015),0.1,1); "
            "clarity=clip(laplacian/250,0.1,1); "
            "margin=clip((p1-p2)/0.3,0.1,1)"
        ),
        "overall_avg_presence_supported_brands": overall_avg,
        "overall_hit_weighted_presence": overall_weighted,
        "supported_brand_count": len(supported),
        "brands": brand_stats,
        "montage": str(montage_path),
        "chart": str(chart_path),
    }
    (out_dir / "presence_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with open(out_dir / "presence_by_brand.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["brand", "count", "avg_presence", "total_presence", "max_presence"])
        w.writeheader()
        w.writerows(brand_stats)
    with open(out_dir / "hits.csv", "w", newline="", encoding="utf-8") as f:
        if hits:
            w = csv.DictWriter(f, fieldnames=list(hits[0].keys()))
            w.writeheader()
            w.writerows(hits)

    readme = out_dir / "README_presence.txt"
    readme.write_text(
        "\n".join(
            [
                "Detection + logo_classifier + presence scores",
                "==================================================",
                "",
                "Pipeline: player YOLO → logo YOLO → containment → logo_classifier → draw brand",
                "",
                "Presence score (per detection):",
                "  presence = det_conf × cls_conf × size × clarity × margin",
                "  size    = clip(sqrt(area_frac / 0.015), 0.1, 1.0)   # bigger logos → more presence",
                "  clarity = clip(LaplacianVar(crop) / 250, 0.1, 1.0) # sharper → more presence",
                "  margin  = clip((top1-top2)/0.3, 0.1, 1.0)          # clearer ID → more presence",
                "",
                "Per-brand avg_presence = mean(presence) over that brand's hits.",
                f"Overall avg (brands with ≥3 hits, excl. unknown): {overall_avg:.4f}",
                f"Hit-weighted overall: {overall_weighted:.4f}",
                "",
                f"Video: {out_video.name}",
                f"Montage: {montage_path.name}",
                f"Chart: {chart_path.name}",
                "",
                "Top brands:",
                *[
                    f"  {b['brand']}: avg={b['avg_presence']:.3f}  n={b['count']}  sum={b['total_presence']:.2f}"
                    for b in brand_stats[:15]
                ],
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(readme.read_text())
    print("OUT →", out_dir)


if __name__ == "__main__":
    main()
