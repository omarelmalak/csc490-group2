Detection + logo_classifier + presence scores
==================================================

Pipeline: player YOLO → logo YOLO → containment → logo_classifier → draw brand

Presence score (per detection):
  presence = det_conf × cls_conf × size × clarity × margin

Per-brand presence_score = avg_presence × duration_s
  avg_presence = mean hit quality; duration_s = unique frames with brand / fps

Video: athletico_real_2023_0_30min_pipeline.mp4
Montage: logo_classes_montage.jpg
Chart: presence_scores_chart.jpg
Timing chart: timing_steps_chart.jpg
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
  emirates: score=40.88  avg=0.567  72.1s  n=3010
  riyadh_air: score=38.94  avg=0.506  76.9s  n=2503
  hyundai: score=33.62  avg=0.341  98.6s  n=3131
  ria_money_transfer: score=22.34  avg=0.259  86.4s  n=2999
  adidas: score=14.08  avg=0.228  61.7s  n=2209
  nike: score=5.16  avg=0.169  30.6s  n=996
