Detection + logo_classifier + presence scores
==================================================

Pipeline: player YOLO → logo YOLO → containment → logo_classifier → draw brand

Presence score (per detection):
  presence = det_conf × cls_conf × size × clarity × margin
  size    = clip(sqrt(area_frac / 0.015), 0.1, 1.0)   # bigger logos → more presence
  clarity = clip(LaplacianVar(crop) / 250, 0.1, 1.0) # sharper → more presence
  margin  = clip((top1-top2)/0.3, 0.1, 1.0)          # clearer ID → more presence

Per-brand avg_presence = mean(presence) over that brand's hits.
Overall avg (brands with ≥3 hits, excl. unknown): 0.3450
Hit-weighted overall: 0.3697

Video: athletico_real_2023_0_30min_pipeline.mp4
Montage: logo_classes_montage.jpg
Chart: presence_scores_chart.jpg
Timing CSV: timing_by_frame.csv
Timing summary: timing_summary.json

Average step timings (ms):
  ms_player_detect: mean=3.26
  ms_logo_detect: mean=2.90
  ms_filtration: mean=0.67
  ms_logo_classify: mean=1.63
  ms_presence_score: mean=1.32
  ms_frame_e2e: mean=10.05

Top brands:
  emirates: avg=0.567  n=3010  sum=1707.04
  riyadh_air: avg=0.506  n=2503  sum=1267.19
  hyundai: avg=0.341  n=3131  sum=1067.29
  ria_money_transfer: avg=0.259  n=2999  sum=775.71
  adidas: avg=0.228  n=2209  sum=504.04
  nike: avg=0.169  n=996  sum=168.27
