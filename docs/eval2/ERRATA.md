# Eval 2 pre-registration: errata

`predictions.md`, `predictions.json` and `PREREGISTERED.txt` are left exactly as written, so their checksums still match. The corrections are recorded here instead.

1. **Timing of the addendum.** The addendum (23:53:54Z) says E3b and E5-lite were added after E3 had produced "one" preliminary unit. The run log shows that all six repeat-1 E3 units had finished on the VM by 23:52:10Z. Only one had been looked at when the addendum was written, but six existed.
2. **"Committed before the run".** `predictions.md`, `analysis/derive_predictions.py` and the design spec describe the predictions as committed before the run. They were written before the run, with local sha256 checksums and timestamps in `PREREGISTERED.txt`, but they were first committed after the run. That is the date of this file's commit. So the pre-registration is self-attested: there is no external timestamp.
3. **Thresholds that changed between the design spec and the final predictions.**
   - Triton reproduction: the spec says ≥ 2×; `predictions.md` says ≥ 1.5×. We measured 1.83×, which misses the spec version.
   - Draft k=4 vs k=2 crossover: the spec says α ≥ 0.7; `predictions.md` says α > 0.85. The latter comes from the calibrated energy model.
   - Tokens per step: `predictions.md` says "≥ 2", while the comment in `derive_predictions.py` says "≥ 3".
4. **The n-gram E4 baseline.** `derive_predictions.py` calls 0.55 the "midpoint" of 0.36 and 0.6. The midpoint is 0.48; 0.55 was a deliberately conservative choice.
5. **The energy model uses measured acceptance.** The model's column (e_step ÷ accepted length) takes vLLM's measured mean accepted length as input. It explains the J/token result given the acceptance; it does not predict the acceptance itself.
6. **"Lossless" ≈ 0.97.** This fraction of identical outputs equals the batch-1 vs batch-16 mismatch of plain decoding (102/105), so read it as numerical noise. Pass rate is the quality measure (see `summary_eval2.md`).
