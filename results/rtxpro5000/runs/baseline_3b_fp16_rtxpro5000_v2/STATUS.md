```
========================== BASELINE RUN STATUS ==========================
run: /data/cs3406/team01/paa-project/runs/baseline_3b_fp16_rtxpro5000_v2
GPU defaults restored at end: {'pl': 0, 'rgc': 0}
this session: 23 min used, 44 min left in slot
repeats complete: 5/5
  install      ok               0.2 min
  download     ok               0.0 min
  sensor       ok               
  engine       ok               
  repeat_01    ok               7.3 min
  repeat_02    ok               7.3 min
  repeat_03    ok               7.4 min
  repeat_04    ok               7.4 min
  repeat_05    ok               7.4 min
  quality_fp16 ok               
  nsys         ok               
  ncu          ok               
  look_fp8kv   failed           
  look_draft   ok               
  look_ngram   ok               
  sweep        27/27 runs ok
  FP16 perplexity (WikiText-2): 9.6732
  energy-optimal for prefill_2k: clk 1545 MHz (0.851 ± 0.040 x default J/token)
  energy-optimal for decode_b1: clk 1545 MHz (0.765 ± 0.041 x default J/token)
  energy-optimal for decode_b16: clk 1800 MHz (0.737 ± 0.070 x default J/token)
key numbers (mean ± 95% CI):
  true idle 7.17 W | loaded idle 40.5 ± 6.0 W | prefill_2k 300.0 ± 0.1 W | decode b1 299.8 ± 0.7 W
  decode b1: 161 ± 0 tok/s, 1.2989 ± 0.0102 J/tok | decode b64: 8184 ± 23 tok/s, 0.0261 ± 0.0006 J/tok
  prefill/decode_b1 power ratio: 1.001 ± 0.002
VERDICT: Baseline COMPLETE.
=========================================================================
```
