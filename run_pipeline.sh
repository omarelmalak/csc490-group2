#!/usr/bin/env bash
# =============================================================================
# run_pipeline.sh — Convenience wrapper for the full detect + classify pipeline
# =============================================================================
#
# What it does
# ------------
# Calls scripts/render_detect_classify_presence.py with default weights.
# Pipeline: player YOLO → logo YOLO → containment → logo_classifier → presence
# Overlay: logo boxes only (brand + presence). Per-frame step timings written.
#
# Match video is required (no hard-coded club/match name). Output dir is derived
# from the video stem unless --out-dir is passed through to the Python script.
#
# Usage
# -----
#   ./run_pipeline.sh --video videos/<match>.mp4 [pipeline flags...]
#   ./run_pipeline.sh videos/<match>.mp4 [pipeline flags...]
#
#   # Optional Wikipedia match-brand subset (inference only):
#   ./run_pipeline.sh --video videos/athletico_real_2023.mp4 \
#     --clubs "Atlético Madrid" "Real Madrid CF" --match-season 2023-24
#
# Defaults (override by passing the same flag again; last wins for argparse)
# -----------------------------------------------------------------------
#   --logo-weights              weights/logo_detector_9_datasets.pt
#   --player-weights            weights/player_detector.pt
#   --logo-classifier-weights   weights/logo_classifier_final.pth
#   --start-minute 0 --end-minute 30
#   --logo-conf 0.45 --max-box-area 0.25 --skip-wide
#   --out-dir outputs/<video_stem>_pipeline_presence
#
# Outputs (under --out-dir)
# -------------------------
#   *_pipeline.mp4, presence_scores_chart.jpg, presence_by_brand.csv,
#   presence_summary.json, hits.csv, timing_*.{csv,json}, match_brands.json, ...
#
# =============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
PY="${ROOT}/.venv/bin/python"
if [[ ! -x "$PY" ]]; then
  PY="$(command -v python3)"
fi

VIDEO=""
USER_ARGS=()

# Parse wrapper-level video selection; everything else is forwarded.
while [[ $# -gt 0 ]]; do
  case "$1" in
    --video)
      [[ $# -ge 2 ]] || { echo "Missing value for --video" >&2; exit 1; }
      VIDEO="$2"
      shift 2
      ;;
    --video=*)
      VIDEO="${1#*=}"
      shift
      ;;
    *.mp4|*.MP4|*.mov|*.MOV|*.mkv|*.MKV)
      # Positional video path (only if --video not already set)
      if [[ -z "$VIDEO" ]]; then
        VIDEO="$1"
      else
        USER_ARGS+=("$1")
      fi
      shift
      ;;
    *)
      USER_ARGS+=("$1")
      shift
      ;;
  esac
done

# If still unset: use sole MP4 under videos/, else require explicit --video
if [[ -z "$VIDEO" ]]; then
  shopt -s nullglob
  CANDIDATES=("${ROOT}/videos"/*.mp4 "${ROOT}/videos"/*.MP4)
  shopt -u nullglob
  if [[ ${#CANDIDATES[@]} -eq 1 ]]; then
    VIDEO="${CANDIDATES[0]}"
    echo "Using only video found in videos/: $(basename "$VIDEO")"
  else
    echo "Usage: $0 --video videos/<match>.mp4 [--clubs ... --match-season ...] [other flags]" >&2
    echo "Put match MP4s in ${ROOT}/videos/ (or pass an absolute/relative path)." >&2
    if [[ ${#CANDIDATES[@]} -gt 1 ]]; then
      echo "Multiple videos found — pick one with --video:" >&2
      for c in "${CANDIDATES[@]}"; do echo "  - $(basename "$c")" >&2; done
    fi
    exit 1
  fi
fi

# Resolve relative paths against repo root when needed
if [[ "$VIDEO" != /* ]]; then
  if [[ -f "${ROOT}/${VIDEO}" ]]; then
    VIDEO="${ROOT}/${VIDEO}"
  elif [[ -f "$VIDEO" ]]; then
    VIDEO="$(cd "$(dirname "$VIDEO")" && pwd)/$(basename "$VIDEO")"
  fi
fi

if [[ ! -f "$VIDEO" ]]; then
  echo "Video not found: $VIDEO" >&2
  exit 1
fi

STEM="$(basename "$VIDEO")"
STEM="${STEM%.*}"
# sanitize stem for directory name
STEM_SAFE="$(echo "$STEM" | tr '[:upper:]' '[:lower:]' | sed -E 's/[^a-z0-9._-]+/_/g; s/_+/_/g; s/^_|_$//g')"
OUT="${ROOT}/outputs/${STEM_SAFE}_pipeline_presence"
mkdir -p "$OUT"

echo "video = $VIDEO"
echo "out   = $OUT"

exec "$PY" "${ROOT}/scripts/render_detect_classify_presence.py" \
  --video "$VIDEO" \
  --logo-weights "${ROOT}/weights/logo_detector_9_datasets.pt" \
  --player-weights "${ROOT}/weights/player_detector.pt" \
  --logo-classifier-weights "${ROOT}/weights/logo_classifier_final.pth" \
  --out-dir "$OUT" \
  --start-minute 0 --end-minute 30 \
  --logo-conf 0.45 --max-box-area 0.25 --skip-wide \
  "${USER_ARGS[@]+"${USER_ARGS[@]}"}"
