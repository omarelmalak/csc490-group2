#!/usr/bin/env bash
# Detect (logo YOLO) → player containment → Doctor classify → presence video/scores.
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
  --doctor-weights "${ROOT}/weights/resnet50_doctor_v2.pth" \
  --out-dir "$OUT" \
  --logo-conf 0.45 --max-box-area 0.25 --skip-wide \
  "$@"
