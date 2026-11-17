# Eval 2 deck: redesign spec

> **Superseded details (2026-11-17, after the spec):** the map slides and the same-tests grid use **1800 MHz**, not 1545 MHz (Eval 1's optimum is flat across 1545–1800 MHz and 1800 is faster), so the clock arrow is 0.86×, lookup + clock is 0.30× at 2.20× speed and draft + clock is 7% better than the arrow sum. FlashInfer's attention share is **34.5%** (`kernel_mha` is attention), not 8%. The built deck (`analysis/build_eval2_deck.js`) is the reference.

Applies to `analysis/build_eval2_deck.js`, `e_figs.py` and `_style.py`. Numbers are checked against `summary_eval2.json`, `predictions.json`, `s5t/passrate.json` and `s5d/raw/`.

## 1. Diagnosis

The deck is honest and ordered, but every slide uses one recipe: bold serif headline, shadowed white cards, a default-strength chart, grey text.

- **Cards everywhere:** 20 shadowed boxes on 12 slides. Predictions and caveats sit beside the chart in boxes, so they read as bolted on.
- **Three typefaces by accident.** Matplotlib here has neither Cambria nor Calibri: figures are DejaVu Sans and slides render in substitutes. Headline, hero number and card title are all bold serif.
- **Marks mean several things.** Orange is the draft model, the attention kernel and "missed". Green is the clock and "held". Outlined marks mean long context, FlashInfer or skipped layers, depending on the chart.
- **Slides 1, 2:** 544 → 148 is a sentence, never drawn. Then nine boxes and four large numbers, none a result.
- **Slides 3, 10:** axes start at zero, so 40% of the plane is empty and the points crowd. Slide 10 adds 11 colliding labels, a seven-entry legend and four cards. Long-context arrows start from a baseline they do not share.
- **Slide 4:** tick and cross tokens hide the interesting part: one test held at 0.99 of its tolerance, one missed at 1.02.
- **Slide 5:** six equal-weight bars in four colours, a second panel, a card: about 16 numbers.
- **Slide 7:** five of seven rows are blank and say "same tests pass": asserted, not shown.
- **Slides 8, 9, 11, 12:** hatching and dominant n = 2 error bars; two unrelated charts; traffic-light dots; a closing list with no picture.
- **Appendix:** no index; slide 4 points to a scorecard that does not exist.

## 2. Creative concept

- **Joule ledger** (waterfall from 544 J). Rejected: the only measured stack (lookup k=4 plus clock) ends near 165 J, above the 148 J headline.
- **Sealed envelope** (predictions opened in turn). Rejected as the spine: 14 of 23 are loose bounds.
- **One map, one arrow at a time.** Chosen.

**The concept.** One picture, the power–speed map, and one sentence: energy is the area under the watts. The opening shows that area with a real power trace. Slide 3 turns its two sides into a map. Each finding adds an arrow. The closing hands the map to Eval 3, whose policy picks the arrow per request.

1. **The map is dark; the evidence is light.** A dark screen means we are back on the map (slides 1, 3, 8, 10, 12).
2. **Outlined = written before the run; filled = measured.** Outlined marks mean nothing else, anywhere.
3. **One arrow per slide.** A map glyph, top right of each evidence slide, shows the arrows earned so far.

Why it fits: Eval 1 had many numbers and no story. Now every result is a position on one picture (Presentation), stacking is arrow addition (Trade-offs), and predictions sit inside the charts they test (Analysis).

## 3. Visual system

**Type.** Two faces, both available to PowerPoint, LibreOffice on the Mac and matplotlib: **Georgia** for headlines, **Arial** for everything else, figures included. Georgia has old-style numerals, so **headlines carry no digits** except "FP8". Present from a PDF.

- Label: Arial Bold 11 pt, capitals, letter-spacing 1.5, muted.
- Headline: Georgia Regular 28 pt, one line, at most 55 characters.
- Hero number: Arial Bold 54–72 pt; its unit at 45% size, regular, muted.
- Statement, one per slide: Arial Bold 18 pt. Body 15 pt. Fine print 11.5 pt.
- Figures: Arial, at least 12 pt. Render at slot size (`figsize` = slot inches, 200 dpi) so sizes are true.

**Palette.**

- Light: surface `FCFCFB`, ink `0B0B0B`, secondary `52514E`, muted `8A8984`, hairline `E6E5E1`, quiet marks `C8C7C2`.
- Dark: surface `18212B`, ink `F4F5F6`, secondary `C8CDD3`, muted `A9B0B8`, grid `2E3A47`, quiet marks `5B6672`.
- Levers, unchanged: lookup `2A78D6` (on dark `5AA2F0`), draft `EB6834`, clock `1BAF7A`, FP8 `EDA100`.
- Missed, or costs more: `E34948`. Held is ink. No green ticks.
- A light slide highlights one lever (two on a comparison); the rest is grey. Text is never in a lever colour.

**Grid.** 13.333 × 7.5 in; side margins 0.7 in; 12 columns of 0.81 in, gutters 0.2 in. Bands: label y 0.40; headline 0.70–1.40; stage 1.70–6.15; fine print 6.30–6.95, three lines at most. Corner glyph 1.5 × 1.0 in at x 11.13, y 0.35.

**Banned.** Rounded rectangles, shadows, chips, tick and cross glyphs, hatching, legends, figure titles, coloured heading dots, title rules, side bars.

**Motif.** The diagonal and the arrow. The corner glyph is a map without text: diagonal, baseline dot, 2.5 pt arrows, the current one in colour. It is a locator, not a chart; cut it first if time is short.

**Predictions.** A two-sided test is an outlined band with the filled measured dot inside (ink) or outside (red). A one-sided bound is an outlined bracket, open on the allowed side, labelled "bound, not a test".

**Naming.** "Prompt lookup" everywhere, "prompt lookup (n-gram)" on first use; rename it in figure labels and in reused slide text.

**Caveats.** One fine-print band, same place on every slide, opening with "LIMITS".

**Caveat ledger (must survive).** Self-attested, and added mid-run: slide 4. Bounds versus tests: 4, 5. n = 2 at long context: 8, 10. Whole-file rewrite is the best case: 1, 5. GPU-only energy: 1, 5, 11. FP8 quality untested at long context: 10, 11. Triton pinned by us; threshold moved from ≥ 2× to ≥ 1.5×: 8. Model uses measured acceptance: 6. 105 edits for energy, 101 for tests: 7. Estimates are not measurements: 12.

**Matplotlib.** `font.family = Arial`; add `theme("dark")`. Direct labels only. Where every mark carries its value, drop the value axis and grid. Error bars 1 pt, no caps.

## 4. Talk: 12 slides, 590 s

Tags (I, R, C, P) follow the plan; cues are speaker notes.

### 1. Hook (dark, 35 s, P)
- Label: "JOULES PER CODE EDIT · TEAM01 · PROGRAMMING AI ACCELERATORS · EVALUATION 2".
- Headline: "Same code edits, same tests passing".
- Visual: `h1_trace_area`, 12 × 4.2 in. Two real NVML traces of the `edit_b1` window, stacked on one time axis labelled "105 edits, back to back (s)": plain decoding (grey, filled, ends at 209 s) above prompt lookup k=8 (blue, filled, ends at 64 s). Y axes 0–300 W. Right of each area, in hero style: "544 J" and "148 J", each with "per edit".
- LIMITS: "GPU energy only (NVML). One request at a time, Qwen2.5-Coder-3B, RTX PRO 6000. Trace: repeat 1 of 3; numbers: mean of 3. At batch 16: 102 → 38.5 J. Whole-file rewrites are the best case for lookup."
- Bottom: three names, repository URL. Cue: "Energy is the area under the watts: 544 joules an edit in grey, 148 in blue. Every lever makes this shape shorter or narrower."

### 2. What we built (light, 40 s, I)
- Headline: "What we built: a joule meter for code edits".
- Visual, native shapes: one hairline with five stations, name above, one line below: "Code edits with tests" (CanItEdit, 105 edits); "vLLM 0.32, unmodified"; "Joule meter" (NVML counter, 20 ms samples); "Test runner"; "Grader" (a script scores 23 predictions). Ours in ink; vLLM grey.
- Hero trio: "8 experiment stages", "5.4 GPU-hours", "54 unit tests".
- Statement: "Ours: the harness, the workload, the quality check and the analysis." Cue: vLLM itself is untouched.

### 3. The map (dark, 55 s, P)
- Headline: "Energy per token is power divided by speed".
- Visual: `plane("teach")`, full stage. Log–log: speed 0.5×–3.6×, power 0.5×–1.15×. Baseline dot "plain decoding". Four parallel equal-energy lines: "same energy", "¾", "½", "¼". Above the first, a 10% red tint, "costs more"; lower right, "cheaper". One green arrow: "lock the clock: 0.87× energy".
- Statement: "A lever is a setting that moves the point." Cue: "Right is faster, down is fewer watts; each parallel line is one price. The clock arrow ends below the line: 13% saved."

### 4. Written first (light, 40 s, R, P)
- Headline: "We wrote the numbers down before we ran".
- Visual: `p1_prediction_strip`, nine rows. X = (measured − predicted) ÷ tolerance, −2 to +2. Outlined band −1 to +1; filled dot, ink inside, red outside. Rows and expected positions: model swap −0.05; prefill ÷ decode power 0.46; FP8 short edits, batch 1 −0.07; batch 16 **1.02**; FP8 32k×4 † 0.09; FP8 16k×16 † 0.39; stack 32k×4 † 0.99; stack 16k×16 † **1.44**; stack + clock 16k×16 † −0.30. Right column, small: predicted ± tolerance → measured.
- Statement: "Nine sharp tests: seven held, two missed."
- Line: "FP8 rows come from one formula: J ratio = (W + KV/2) ÷ (W + KV)."
- LIMITS: "Checksummed and timestamped before the run, committed after it: self-attested. † Added mid-run, after six E3 units existed, from Eval 1 data only. 14 further predictions were one-sided bounds (13 met, 1 no data): backup A2, not counted as tests." Cue: weaknesses first; point at the dot on the edge.

### 5. Finding 1 (light, 60 s, R, C)
- Headline: "Prompt lookup cuts an edit's energy to about a quarter".
- Visual: `e3_j_per_edit`, one panel, the six bars as now (544, 544, 328, 321, 194, 148 J). Grey, except lookup k=8 (blue) and k=4 (45% tint). "544 J" and "148 J" bold 20 pt. Outlined brackets at the registered bounds, placed at ratio × the plain bar and labelled as ratios: "≤ 0.60×" (lookup k=4), "≤ 0.83×" (draft k=2), "≤ 0.93×" (draft k=4); one caption, "written before (bound, not a test)".
- Statement: "Edits copy their input, so lookup guesses long runs for free."
- LIMITS: "One request at a time, n = 3; ± is the repeat-to-repeat 95% interval. Whole-file rewrite is the best case for lookup. Batching stacks with it: 102 J at batch 16, 38.5 J with lookup. GPU energy only." Cue: 544, 148, 3.7×.

### 6. Why (light, 50 s, R, C)
- Headline: "A step must accept more tokens than it costs".
- Visual: `e4b_breakeven`, left 7.6 in, four rows, log axis 1–5. Outlined diamond = step cost in plain decode steps, calibrated on Eval 1 chat (1.07, 1.07, 1.77, 2.55). Filled dot = tokens accepted per step, measured (lookup k=8 4.36, lookup k=4 3.22, draft k=2 2.94, draft k=4 4.80). A bar in the lever colour joins them; its length is the saving. Row ends: "model 0.25 · measured 0.27", "0.33 · 0.36", "0.60 · 0.60", "0.53 · 0.59".
- Right: statement "Speculation pays when tokens accepted per step exceed the step cost." Then "Exact where calibrated; 7–11% low as the verify pass widens."
- LIMITS: "The model takes measured acceptance as input; it does not predict acceptance." Cue: 1.07, 1.77, within 11%.

### 7. Quality (light, 50 s, R, C)
- Headline: "The same tests pass, except with the FP8 cache".
- Visual: `e5b_same_tests`. Five rows of 101 cells, one per problem, one fixed order: the 38 that pass with plain decoding first. Pass = ink fill, fail = pale grey fill (`E6E5E1`). Rows: plain decoding, lookup k=8, draft k=2, 1545 MHz clock (four identical patterns), FP8 KV (nine red cells inside the 38, two new ink cells outside). Right column: "38 / 101" four times, "31 / 101".
- Statement: "One request at a time, speculation and a locked clock leave the same 38 edits passing."
- LIMITS: "Scored on the 101 problems whose reference passes and original fails; energy uses all 105. At batch 16 speculation stays within one problem (38–39). FP8 KV: 9 lost, 2 gained (sign test p ≈ 0.07); at batch 16, 11 lost, 2 gained (p ≈ 0.02). vLLM default scales, uncalibrated; no energy saved at this context (0.996×)." Cue: a 3B model; the comparison is paired.

### 8. Finding 2 (dark, 65 s, R, C)
- Ask first: "At 16k context, does a draft model save energy or cost it?"
- Headline: "Same lever, two kernels, opposite arrows".
- Visual: `plane("longctx")`, 16k×16, own baseline. Two bold orange arrows: to (0.59, 0.67), "Triton attention: 1.15× energy"; to (1.27, 0.96), "FlashInfer: 0.75× energy". The lookup pair thin blue: "1.19×", "0.83×".
- Statement: "The long-context penalty we reported was the kernel, not speculation."
- LIMITS: "n = 2. Each arrow starts from plain decoding on its own backend; the two baselines cost the same (1.00). At 32k × 4: 1.83 ± 0.82 against 0.72 ± 0.25. Bounds written before: Triton ≥ 1.5× (the design draft said ≥ 2×), FlashInfer ≤ 1.0×. We pinned Triton in Eval 1 and 2; vLLM's own default here was not measured."

### 9. Mechanism (light, 45 s, R)
- Headline: "Where the time went: one attention kernel".
- Visual: `e7_kernel_time`, three 100% bars. Attention in ink, matrix multiplies and other in greys. Only attention is labelled: "41%", "90%", "35%".
- Statement: "With a draft model, Triton's attention takes 90% of GPU time; FlashInfer's takes 35%."
- LIMITS: "Nsight Systems, 32k context × batch 4. We have not confirmed which Triton code path ran, nor profiled FlashInfer without speculation." Cue: Eval 1's "busy at half power" now has a cause.

### 10. Trade-offs (dark, 60 s, C)
- Headline: "Levers stack: on this map, arrows add".
- Visual: `plane("stack")`, short edits only. Solid arrows: lookup k=4 to (2.41, 0.86); clock at 1545 MHz to (0.82, 0.71); draft k=2 to (1.29, 0.78). Dashed copies of the clock arrow from the lookup and draft tips. Measured stacks as filled dots: lookup + clock (1.95, 0.59), draft + clock (1.17, 0.55). Labels: "lands on it: 0.30× energy at 1.95× speed"; "9% less energy than the arrows add up to".
- Statement: "Lookup and a locked clock multiply to within 2%."
- LIMITS: "Short edits, one request at a time, n = 3. Dashed arrows are arithmetic, not registered predictions. Long context has its own baseline (n = 2): draft + FP8 + clock reaches 0.50×, FP8's quality there is untested, and draft × FP8 at 16k missed its stacking test." Cue: draft steps wait on kernel launches, not the clock.

### 11. What remains (light, 50 s, P, I)
- Headline: "What is established, and what is not yet".
- Visual: three text columns, no boxes; each label states its standard of evidence.
  - Labels: "ESTABLISHED · MEASURED, WITH A MECHANISM"; "SUGGESTIVE · n ≤ 2, OR PERPLEXITY ONLY"; "OPEN · NOT MEASURED".
  - Items: the current slide 11 wording, with two edits. The kernel line ends "(n = 2, plus profile)". The third Open line becomes "FP8 quality at long context; calibrated scales; one GPU, one model size". The Eval 3 sentence moves to slide 12. Cue: answer the rubric question in its own words.

### 12. Close (dark, 40 s, P, I)
- Headline: "Next: a policy that picks the arrow".
- Visual: `plane("final")`, left 7 in, two measured panels: "short edit" (slide 10's arrows) and "long context" (slide 8's opposite arrows). No estimated points.
- Right: the three numbered sentences of the current slide 12, unchanged.
- Statement: "Eval 3: an energy-aware policy over unmodified vLLM that picks the lever combination per request type, against stock vLLM, the best fixed setup and an oracle."
- LIMITS: "Offline estimate: the oracle beats the best fixed setup by 7–13%, and the best fixed setup flips with the traffic mix. Most cells are products of measured ratios, not measurements." Cue: "Eval 2 drew the map. Eval 3 picks the route. The kernel result becomes a rule: never speculate on Triton at long context."

## 5. Appendix

- **A0 index** replaces the divider: dark, two columns, each line a question and its slide ("Were the predictions too easy? → A2"), with pptxgenjs slide hyperlinks. Use the plan's ten Q&A questions.
- **Order:** A1 measurement and six errata; A2 scorecard of all 23 (new: nine tests, then 14 bounds); A3 edit table, batch-16 bars; A4 all quality rows; A5 speculation model, scatter; A6 long context; A7 FP8 perplexity; A8 kernel counters; A9 caps versus clocks; A10–A12 literature; A13 threats; A14 Eval 3 design and headroom table, estimates in grey italic.
- **Each slide:** label "BACKUP · A3", a headline that is the question it answers, a "back to slide n" link, the LIMITS band.
- **Tables:** no fills or vertical rules; 0.5 pt hairlines between rows; muted header labels; first column bold; numbers right-aligned; at most one bold row; 13 pt minimum.

## 6. Figure changes (`e_figs.py`)

- **New `h1_trace_area`.** From `s5d/traces/r1_none_fp16kv.csv` and `r1_ngram8_fp16kv.csv`, cropped to `edit_b1` with `s5d/raw/*.json`. Check: 56,969 J and 15,470 J over 105 edits.
- **`plane(state, theme, mini)` replaces `e1`, `e2`.** Log–log, cropped to the data, equal-energy lines parallel. States `teach`, `longctx`, `stack`, `final`. `mini=True` gives the corner glyphs for slides 5, 6, 7, 9 and 11: lookup; plus draft; plus FP8, which does not move; the kernel pair; all. One baseline per panel. Power = J ratio × speed ratio for every point, so arrows add consistently.
- **New `p1_prediction_strip`.** From `predictions.json` (`op == "within"`) and the measured values in `summary_eval2.json`.
- **`e3_j_per_edit`.** As slide 5, no axis; the two-panel version moves to A3.
- **New `e4b_breakeven`.** `e4_model_vs_measured` moves to A5.
- **New `e5b_same_tests`.** From `per_id`; timeouts count as fails. `e5_paired_flips` moves to A4.
- **`e7_kernel_time`.** As slide 9.
- **`e6`, `e8`, `e9`.** Appendix only; `e6` and `e9` swap hatching for solid and 45% tint.

## 7. Risks

- **Unfamiliar log–log map.** Slide 3 teaches it with one arrow. Never compare lengths across panels.
- **"Arrows add" read as a prediction.** It is arithmetic: dashed, never outlined; the fine print says so.
- **The hook trace is one repeat.** Label it; print the three-repeat means.
- **Dark slides in a bright room.** Test on the projector; `theme("light")` must render the same maps.
- **Gimmicks.** Only "map" and "arrow"; "route" once, at the end. No kettle icon: the plan's kettle line is a spoken aside at most, with "GPU energy only".
