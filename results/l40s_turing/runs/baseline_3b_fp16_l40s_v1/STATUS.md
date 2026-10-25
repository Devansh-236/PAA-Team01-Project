```
========================== BASELINE RUN STATUS ==========================
run: /home/cs3.406-a/team01_PAA/runs/baseline_3b_fp16_l40s_v1
this session: 5 min used, 475 min left in slot
repeats complete: 5/5
  install      ok               24.7 min
  download     ok               14.0 min
  sensor       ok               
  engine       ok               
  repeat_01    ok               7.9 min
  repeat_02    ok               8.0 min
  repeat_03    ok               8.0 min
  repeat_04    ok               8.0 min
  repeat_05    ok               8.0 min
  nsys         ok               
  ncu          ok               
  look_fp8kv   ok               
  look_draft   ok               
  look_ngram   ok               
key numbers (mean ± 95% CI):
  true idle 33.11 W | loaded idle 87.8 ± 1.8 W | prefill_2k 346.4 ± 1.3 W | decode b1 284.9 ± 6.3 W
  decode b1: 103 ± 0 tok/s, 2.7470 ± 0.0640 J/tok | decode b64: 5380 ± 14 tok/s, 0.0598 ± 0.0011 J/tok
  prefill/decode_b1 power ratio: 1.216 ± 0.025
VERDICT: Baseline COMPLETE.
=========================================================================
```
