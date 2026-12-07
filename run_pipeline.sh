#!/usr/bin/env bash
# =============================================================================
# run_pipeline.sh — Convenience wrapper for the full detect + classify pipeline
# =============================================================================
#
# What it does
# ------------
# Calls scripts/render_detect_classify_presence.py with the repo's default
# weights and video paths. Pipeline:
#   player YOLO → logo YOLO → containment → logo_classifier → presence scores
#
# Inputs (defaults; override via flags passed through to the Python script)
# -----------------------------------------------------------------------
#   videos/athletico_real_2023.mp4     Match video (or local-data fallback)
#   weights/logo_detector.pt           1-class logo YOLO
#   weights/player_detector.pt         Player YOLO
#   weights/logo_classifier.pth     logo_classifier weights
#   Extra args after the script name are forwarded (e.g. --start-minute)
#   Optional match-brand restriction (Wikipedia scrape → classifier subset):
#     --clubs "Atlético Madrid" "Real Madrid CF" --match-season 2023-24
#     --extra-brands "ea sports"
#
# Outputs
# -------
#   outputs/atletico_pipeline_presence/
#     *_pipeline.mp4
#     logo_classes_montage.jpg
#     presence_scores_chart.jpg
#     presence_by_brand.csv / presence_summary.json / hits.csv
#     match_brands.json   (when --clubs / --manual-brands is used)
#
# Examples
# --------
#   ./run_pipeline.sh
#   ./run_pipeline.sh --start-minute 0 --end-minute 10
#   ./run_pipeline.sh --clubs "Atlético Madrid" "Real Madrid CF" --match-season 2023-24
#
# =============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
PY="${ROOT}/.venv/bin/python"
if [[ ! -x "$PY" ]]; then
  PY="$(command -v python3)"
fi

OUT="${ROOT}/outputs/atletico_pipeline_presence"
mkdir -p "$OUT"

VIDEO="${ROOT}/videos/athletico_real_2023.mp4"
if [[ ! -f "$VIDEO" ]]; then
  # Fall back to local-data workspace video if present
  ALT="/Users/oelmalak.22/Desktop/csc490/local-data/jersey_logo_workspace/videos/athletico_real_2023.mp4"
  if [[ -f "$ALT" ]]; then
    VIDEO="$ALT"
  else
    echo "Missing video: put athletico_real_2023.mp4 in ${ROOT}/videos/" >&2
    exit 1
  fi
fi

exec "$PY" "${ROOT}/scripts/render_detect_classify_presence.py" \
  --video "$VIDEO" \
  --logo-weights "${ROOT}/weights/logo_detector.pt" \
  --player-weights "${ROOT}/weights/player_detector.pt" \
  --logo-classifier-weights "${ROOT}/weights/logo_classifier.pth" \
  --out-dir "$OUT" \
  --logo-conf 0.45 --max-box-area 0.25 --skip-wide \
  "$@"
