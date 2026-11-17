// Build the Eval 2 deck ("one map, one arrow at a time"; spec: docs/eval2/deck_redesign.md).
//   python3 analysis/deck_figs.py && python3 analysis/e_figs.py && DECK=1 python3 analysis/e_figs.py
//   NODE_PATH=<node_modules> PPTX_SKILL=<pptx skill dir> node analysis/build_eval2_deck.js <node_modules>
// Every number comes from results/rtxpro6000_g4_eval2/summary_eval2.json or docs/eval2/*.json, read here or in the figure scripts.
const path = require("path");
const fs = require("fs");
const NM = process.argv[2] || "";
const pptxgen = require(NM ? path.join(NM, "pptxgenjs") : "pptxgenjs");
const ROOT = path.dirname(__dirname);
const S = JSON.parse(fs.readFileSync(path.join(ROOT, "results/rtxpro6000_g4_eval2/summary_eval2.json"), "utf8"));
const PASS = JSON.parse(fs.readFileSync(path.join(ROOT, "results/rtxpro6000_g4_eval2/s5t/passrate.json"), "utf8")).units;
const OUT = path.join(ROOT, "Team01_Evaluation2.pptx");
const DECKFIG = (n) => path.join(ROOT, "figures/eval2/deck", n);
const FIG = (n) => path.join(ROOT, "figures/eval2", n);
const m = (d) => (d && typeof d === "object" ? d.mean : d);
const f2 = (x) => (Math.round(x * 100 + 1e-9) / 100).toFixed(2);

const THEME = {
  name: "Team01 Eval2", headFontFace: "Georgia", bodyFontFace: "Arial",
  colors: { dk1: "0B0B0B", lt1: "FFFFFF", dk2: "18212B", lt2: "FCFCFB", accent1: "2A78D6", accent2: "EB6834", accent3: "1BAF7A",
            accent4: "EDA100", accent5: "52514E", accent6: "8A8984", hlink: "2A78D6", folHlink: "52514E" },
};
const LT = { bg: "FCFCFB", ink: "0B0B0B", ink2: "52514E", muted: "8A8984", hair: "E6E5E1" };
const DK = { bg: "18212B", ink: "F4F5F6", ink2: "C8CDD3", muted: "A9B0B8", hair: "2E3A47" };
const MX = 0.7, CW = 11.93;

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
pres.title = "Team01 Evaluation 2: joules per code edit";
pres.author = "Team01"; pres.subject = "Programming AI Accelerators, Evaluation 2"; pres.company = "Team01";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };

for (const [name, P] of [["DARK", DK], ["LIGHT", LT]]) {
  pres.defineSlideMaster({
    title: name, background: { color: P.bg },
    objects: [{ placeholder: { options: { name: "title", type: "title", x: MX, y: 0.68, w: CW, h: 0.72, fontSize: 28, bold: false,
      color: P.ink, fontFace: "Georgia", valign: "middle", align: "left", margin: 0 }, text: "" } }],
    slideNumber: { x: 12.13, y: 7.05, w: 0.5, h: 0.25, fontSize: 9, color: P.muted, align: "right", fontFace: "Arial" },
  });
}

// ---------- helpers ----------
const P = (slide) => (slide._dark ? DK : LT);
function T(slide, t, o) { slide.addText(t, Object.assign({ isTextBox: true, fontFace: "Arial", fontSize: 15, color: P(slide).ink, valign: "top", margin: 0 }, o)); }
function label(slide, t) { T(slide, t.toUpperCase(), { x: MX, y: 0.36, w: 9.5, h: 0.25, fontSize: 11, bold: true, color: P(slide).muted, charSpacing: 1.5 }); }
function statement(slide, t, y, o) { T(slide, t, Object.assign({ x: MX, y, w: CW, h: 0.45, fontSize: 18, bold: true }, o || {})); }
function limits(slide, t, y, h) {
  T(slide, [{ text: "LIMITS   ", options: { bold: true, color: P(slide).muted, charSpacing: 1.5 } }, { text: t, options: { color: P(slide).ink2 } }],
    { x: MX, y: y || 6.3, w: CW, h: h || 0.65, fontSize: 11.5 });
}
function pngSize(file) { const b = fs.readFileSync(file); return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) }; }
function img(slide, file, x, y, w, alt) {           // figures are rendered at slot size; place at their own aspect
  const s = pngSize(file);
  const h = w * s.h / s.w;
  slide.addImage({ path: file, x, y, w, h, altText: alt, objectName: path.basename(file) });
  return h;
}
function slide(dark, lab, title, section) {
  const s = pres.addSlide({ masterName: dark ? "DARK" : "LIGHT", sectionTitle: section });
  s._dark = dark;
  if (lab) label(s, lab);
  s.addText(title, { placeholder: "title" });
  return s;
}
const hair = (s, x, y, w) => s.addShape(pres.shapes.LINE, { x, y, w, h: 0, line: { color: "C8C7C2", width: 0.75 }, objectName: `hair${y}` });

// Hairline table: no fills, no vertical rules, muted header, first column bold, numbers right-aligned.
function table(s, header, rows, o) {
  const pal = P(s), align = o.align || header.map((_, j) => (j === 0 ? "left" : "right"));
  const B = () => [{ type: "none" }, { type: "none" }, { type: "solid", pt: 0.5, color: pal.hair }, { type: "none" }];
  const hdr = header.map((h, j) => ({ text: h, options: { bold: true, color: pal.muted, fontSize: 11, align: align[j], border: B() } }));
  const body = rows.map((r) => r.map((c, j) => {
    const cell = typeof c === "object" && c !== null && c.text !== undefined ? c : { text: String(c) };
    return { text: cell.text, options: Object.assign({ bold: j === 0, align: align[j], border: B(), color: pal.ink }, cell.options || {}) };
  }));
  const opt = Object.assign({ x: MX, y: 1.65, w: CW, fontFace: "Arial", fontSize: 13, valign: "middle", margin: [0.04, 0.08, 0.04, 0.08] }, o);
  delete opt.align;
  s.addTable([hdr, ...body], opt);
}

// Slide numbers are fixed so the index and back links can point at them.
const TALK = 12, A = (k) => TALK + 1 + k;     // A(0) = index (slide 13), A(1) = 14, ...
const back = (s, n) => T(s, `← back to slide ${n}`, { x: 10.13, y: 0.36, w: 2.5, h: 0.25, fontSize: 11, color: P(s).muted, align: "right",
  hyperlink: { slide: n, tooltip: `slide ${n}` } });

// =====================================================================  TALK
pres.addSection({ title: "Talk" });
const e2 = (c, k, ph = "edit_b1") => m(S.e2[c][ph][k]);

// 1 ---- hook
let s = slide(true, "Joules per code edit · Team01 · Programming AI Accelerators · Evaluation 2", "Same code edits, same tests passing", "Talk");
img(s, DECKFIG("h1_trace_area.png"), 0.65, 1.55, 12.0, "Two GPU power traces of the same 105 code edits: plain decoding takes 209 s, prompt lookup 64 s");
limits(s, `GPU energy only (NVML). One request at a time, Qwen2.5-Coder-3B, RTX PRO 6000. Trace: repeat 1 of 3; numbers: mean of 3. At batch 16: ${e2("none_fp16kv", "J_per_edit", "edit_b16").toFixed(0)} → ${e2("ngram8_fp16kv", "J_per_edit", "edit_b16").toFixed(1)} J. Whole-file rewrites are the best case for lookup.`, 5.85, 0.5);
T(s, "Devansh Varshney · Aryan Chaudhary · Paarth Jindal", { x: MX, y: 6.55, w: 8, h: 0.3, fontSize: 14, color: DK.ink });
T(s, "github.com/Devansh-236/PAA-Team01-Project", { x: MX, y: 6.85, w: 8, h: 0.3, fontSize: 11, color: DK.muted, hyperlink: { url: "https://github.com/Devansh-236/PAA-Team01-Project" } });
s.addNotes("35 s. Energy is the area under the watts: 544 joules an edit in grey, 148 in blue, with the same tests passing. Every lever we test makes this shape shorter or narrower. Eval 1 measured the levers on chat; today it's code edits, each checked against its tests.");

// 2 ---- what we built
s = slide(false, "What we built", "What we built: a joule meter for code edits", "Talk");
hair(s, 1.95, 2.62, 9.43);
const stations = [["Code edits with tests", "CanItEdit, 105 edits", true], ["vLLM 0.32, unmodified", "Coder-3B + 0.5B draft", false],
  ["Joule meter", "NVML counter, 20 ms samples", true], ["Test runner", "every edit run against its tests", true], ["Grader", "a script scores 23 predictions", true]];
stations.forEach(([a, b, ours], i) => {
  const cx = 1.95 + i * 2.3575;
  s.addShape(pres.shapes.OVAL, { x: cx - 0.09, y: 2.53, w: 0.18, h: 0.18, fill: { color: ours ? LT.ink : "C8C7C2" }, line: { type: "none" }, objectName: `st${i}` });
  T(s, a, { x: cx - 1.15, y: 1.9, w: 2.3, h: 0.5, fontSize: 15, bold: true, align: "center", valign: "bottom", color: ours ? LT.ink : LT.muted });
  T(s, b, { x: cx - 1.15, y: 2.85, w: 2.3, h: 0.55, fontSize: 13, align: "center", color: ours ? LT.ink2 : LT.muted });
});
[["7", "experiments", "plus profiling and test scoring"], ["5.4", "GPU-hours", "52 compute units, one Colab session"], ["55", "unit tests", "dry run on a fake vLLM before any GPU"]].forEach(([n, u, sub], i) => {
  const x = MX + i * 4.0;
  T(s, [{ text: n, options: { fontSize: 60, bold: true } }, { text: "  " + u, options: { fontSize: 27, color: LT.muted } }], { x, y: 3.7, w: 3.9, h: 1.05, valign: "bottom" });
  T(s, sub, { x, y: 4.8, w: 3.8, h: 0.35, fontSize: 13, color: LT.ink2 });
});
statement(s, "Ours: the harness, the workload, the quality check and the analysis.", 5.55);
limits(s, `vLLM itself is untouched. Model swap check: Coder-3B ÷ Qwen2.5-3B decode energy = ${m(S.e1.coder_vs_qwen.decode_b1_J).toFixed(3)}×, so the Eval 1 results carry over to the coding model.`, 6.3, 0.5);
s.addNotes("40 s. Grey is what we didn't write: vLLM. Everything in black is ours: the code-edit workload with tests, the energy meter, the test runner, and a grader that scored predictions we wrote before the run. Seven experiments, 5.4 GPU-hours, 55 unit tests, all dry-run on a fake vLLM first. At batch 1 the coding model's decode energy matches the Eval 1 model to within a tenth of a percent (batch 16: 1.004 ± 0.023).");

// 3 ---- the map
s = slide(true, "The map", "Energy per token is power divided by speed", "Talk");
img(s, DECKFIG("map_teach.png"), MX, 1.6, CW, "Log-log map of power against speed with parallel equal-energy lines and one clock arrow");
statement(s, "A lever is a setting that moves the point.", 5.65);
limits(s, "Both axes are ratios to plain decoding on log scales, so equal-energy lines are parallel and stacked levers add tip to tail.", 6.25, 0.5);
s.addNotes("55 s. Right is faster, down is fewer watts. Energy per token is power over speed, so every dashed line is one price: same energy, three quarters, half, a quarter. Above the first line a setting costs more. Locking the SM clock at 1800 MHz moves the point down and a little left; it ends below the line: 14 percent less energy for 7 percent less speed. Going lower, to 1545 MHz, saves no more energy and is slower. Every finding today is one more arrow on this map.");

// 4 ---- finding 1
s = slide(false, "Finding 1 · prompt lookup", "Prompt lookup cuts an edit's energy to about a quarter", "Talk");
img(s, DECKFIG("e3_j_per_edit_single.png"), MX, 1.6, CW, "GPU energy per code edit for six settings, with the bounds registered before the run");
statement(s, "Edits copy their input, so lookup guesses long runs for free.", 5.35);
limits(s, `Brackets are bounds written before the run (self-attested; scorecard on slide 10). One request at a time, n = 3; repeat-to-repeat 95% intervals are within 4% of each bar. Whole-file rewrite is the best case for lookup. Batching stacks with it: ${e2("none_fp16kv", "J_per_edit", "edit_b16").toFixed(0)} J at batch 16, ${e2("ngram8_fp16kv", "J_per_edit", "edit_b16").toFixed(1)} J with lookup. GPU energy only.`, 6.0, 0.75);
s.addNotes("60 s. GPU energy per edit. Plain decoding: 544 J. Prompt lookup with k = 8: 148 J, 3.7 times less. Why: an edited file copies most of its input, so the lookup proposer, which just searches the prompt, guesses long runs that get accepted: 3.2 tokens per step with k = 4, 4.4 with k = 8. The brackets are bounds we wrote down first; they were loose, so they aren't tests. Caveat: CanItEdit asks for whole-file rewrites, the best case for copying.");

// 5 ---- why
s = slide(false, "Finding 1 · why", "A step must accept more tokens than it costs", "Talk");
img(s, DECKFIG("e4b_breakeven.png"), MX, 1.6, 7.6, "Step cost against tokens accepted per step for four speculation settings");
T(s, "Speculation pays when tokens accepted per step exceed the step cost.", { x: 8.65, y: 1.95, w: 3.98, h: 1.3, fontSize: 20, bold: true });
T(s, "J ratio = step cost ÷ tokens accepted per step", { x: 8.65, y: 3.45, w: 3.98, h: 0.7, fontSize: 14, color: LT.ink, fontFace: "Georgia" });
T(s, "Exact where calibrated (draft k = 2); measured is 7–11% above the model as the verify pass widens, because checking 5–9 tokens costs more than one plain step.", { x: 8.65, y: 4.3, w: 3.98, h: 1.3, fontSize: 14, color: LT.ink2 });
limits(s, "The model takes measured acceptance as input; it does not predict acceptance. Step costs were calibrated on Eval 1 chat data (draft step = 0.66× a target step in time, 0.59× its power).", 6.15, 0.6);
s.addNotes("50 s. The diamond is what one speculative step costs, in plain decode steps, calibrated on Eval 1: 1.07 for lookup, 1.77 for a k = 2 draft, 2.55 for k = 4. The dot is how many tokens a step actually yields on edits. The gap is the saving, and the energy ratio is just the diamond divided by the dot. It is exact where we calibrated it; for wide verification the measured energy is 7 to 11 percent above the model. It needs acceptance as an input.");

// 6 ---- quality
s = slide(false, "Quality", "The same tests pass, except with the FP8 cache", "Talk");
img(s, DECKFIG("e5b_same_tests.png"), MX, 1.7, CW, "Per-problem pass/fail grid for five settings over 101 problems");
statement(s, "One request at a time, speculation and a locked clock leave the same 38 edits passing.", 4.85);
limits(s, "Scored on the 101 problems whose reference passes and original fails; energy uses all 105. At batch 16 speculation stays within one problem (38–39). FP8 KV: 9 lost, 2 gained (sign test p ≈ 0.07); at batch 16, 11 lost, 2 gained (p ≈ 0.02). vLLM default scales, uncalibrated; no energy saved at this context (0.996×).", 5.75, 0.95);
s.addNotes("50 s. Each square is one problem; black passes. The first block is the 38 that pass with plain decoding. Lookup, the draft model and the locked clock produce the identical pattern: those levers are free. FP8 KV, the only lever that changes the numbers the model reads, loses nine of them, the red squares, and gains two. A 3B model passes 38 of 101; the comparison is paired per problem.");

// 7 ---- finding 2
s = slide(true, "Finding 2 · long context", "Same lever, two kernels, opposite arrows", "Talk");
img(s, DECKFIG("map_longctx.png"), MX, 1.6, CW, "Long-context map: the same draft model costs energy on Triton and saves on FlashInfer");
statement(s, "The long-context penalty we reported was the kernel, not speculation.", 5.65);
const e3s = (be) => { const d = S.e3[be].draft2.ctx_b4_32k.J_ratio; return `${f2(m(d))} ± ${f2(d.ci95)}`; };
limits(s, `Arrows: 16k context × batch 16, n = 2, each from plain decoding on its own backend (the two baselines cost the same, 1.00). The bounds were registered at 32k × 4: Triton ≥ 1.5× (the design draft said ≥ 2×), FlashInfer ≤ 1.0×; measured there ${e3s("TRITON_ATTN")} against ${e3s("FLASHINFER")}. We pinned Triton in Eval 1 and 2; vLLM's own default here was not measured.`, 6.15, 0.85);
s.addNotes("65 s. Ask the room first: at 16k context, does a draft model save energy or cost it? Same model, same prompts, same load of 16 sequences at 16k. On Triton's attention the arrow goes left into the red: 1.15 times the energy. On FlashInfer it goes right: 0.75. Lookup does the same thing, thinner arrows. In Eval 1 we blamed speculation; it was the kernel. We pinned Triton ourselves in Eval 1 to keep the backend fixed across FP16 and FP8.");

// 8 ---- mechanism
s = slide(false, "Finding 2 · mechanism", "Where the time went: one attention kernel", "Talk");
img(s, DECKFIG("e7_kernel_time_single.png"), MX, 1.75, CW, "Share of GPU kernel time spent in attention for three long-context configurations");
statement(s, "With a draft model, Triton's attention takes 90.5% of GPU time; FlashInfer's takes 34.5%.", 4.95);
limits(s, "Nsight Systems, 32k context × batch 4. We have not confirmed which Triton code path ran, nor profiled FlashInfer without speculation. Decode matrix multiplies run at 76–86% of peak memory bandwidth and ≤ 25% of compute (backup A8).", 6.05, 0.7);
s.addNotes("45 s. Nsight Systems, kernel time by class. Without speculation, attention is 41 percent on Triton. Add a draft model and Triton's attention takes 90 percent of the GPU. FlashInfer with the same draft model: 35 percent, less than Triton without speculation. Eval 1's 'busy at half power' now has a cause. In the Eval 3 policy this becomes a rule: never speculate on Triton at long context.");

// 9 ---- trade-offs
s = slide(true, "Trade-offs", "Levers stack: on this map, arrows add", "Talk");
img(s, DECKFIG("map_stack.png"), MX, 1.6, CW, "Short-edit map: lookup, draft and clock arrows, with the clock arrow copied onto each tip and the measured stacks");
statement(s, "Lookup and a locked clock multiply to within 2%.", 5.6);
limits(s, "Short edits, one request at a time, n = 3, clock at 1800 MHz (Eval 1's optimum is flat across 1545–1800 MHz; 1800 is faster). The clock was tested with lookup k = 4 only; lookup k = 8 alone reaches 0.27× at 3.2× speed, and k = 8 + clock (≈ 0.24×, estimated) is an Eval 3 run. Dashed arrows are arithmetic, not registered predictions. Long context (own baseline, n = 2): draft + FP8 + 1545 MHz reaches 0.50×; FP8's quality there is untested; draft × FP8 at 16k missed its stacking test.", 6.02, 0.98);
s.addNotes("60 s. Because the map is logarithmic, stacking two levers is adding two arrows. Copy the clock arrow onto the lookup tip: the measured stack lands on it, 0.30 times the energy at 2.2 times the speed. Copy it onto the draft tip: the measured point lands 7 percent better. Our explanation, not yet tested: draft steps wait on kernel launches, which the clock doesn't slow. The role of the clock: speculation buys speed; the clock spends spare speed against a latency target. It is a trade, not a free win: lookup + clock is slower than lookup alone. If asked why lock the clock when lookup k = 8 alone reaches 0.27×: we tested the clock with k = 4 only; k = 8 + clock is estimated at about 0.24× and is an Eval 3 run.");

// 10 ---- scorecard (moved here so every row is familiar)
s = slide(false, "Scorecard", "We wrote these numbers down before we ran", "Talk");
img(s, DECKFIG("p1_prediction_strip.png"), MX, 1.55, CW, "Nine two-sided predictions: each tolerance band with the measured value");
statement(s, "Nine sharp tests: six clearly inside, two on the edge, one clearly out.", 5.2);
T(s, "The bytes model, J ratio = (W + KV/2) ÷ (W + KV), held at long context: FP8 predicted 0.783 and 0.698, measured 0.788 and 0.722. It missed the small saving it expected at batch 16 on short edits.", { x: MX, y: 5.62, w: CW, h: 0.6, fontSize: 14, color: LT.ink2 });
limits(s, "Checksummed and timestamped before the run, committed after it: self-attested. † Added mid-run, after six E3 units existed, from Eval 1 data only. 14 further predictions were one-sided bounds (13 met, 1 no data): backup A2, not counted as tests.", 6.3, 0.7);
s.addNotes("45 s. Here is the scorecard. Every row is a number we wrote down with a tolerance before the run, from two simple models built on Eval 1 data; the box is the tolerance and the dot is what we measured. Six sit clearly inside. Two sit on the edge: one stacking test held at 0.99 of its tolerance, and FP8 at batch 16 missed at 1.02, where the bytes model expected a small saving we didn't see. One is clearly out: draft times FP8 stacking at 16k. Say the long-context FP8 result aloud: predicted 0.78 and 0.70, measured 0.79 and 0.72; that is the evidence for the FP8 line on the next slide. And the honest part: the predictions were checksummed before the run but committed after it, and the daggered rows were added mid-run. The other 14 were loose one-sided bounds, so we don't count them.");

// 11 ---- what remains
s = slide(false, "What remains", "What is established, and what is not yet", "Talk");
const cols = [
  ["Established · measured, with a mechanism", ["Speculation cuts edit energy to 0.27–0.60× with the same tests passing (n = 3)", "The long-context penalty is the attention kernel under verification (n = 2, same sign at both sizes, plus a profile)", "FP8 energy follows bytes moved at long context (n = 2, both tests held); it saves nothing on short edits", "Decode is memory-bound, prefill compute-bound (kernel counters)"]],
  ["Suggestive · thin evidence, or perplexity only", ["FP8's error sits in 4 boundary layers: perplexity only, strongest at 32k", "Edits with a 16k shared repo context still save (0.36×): n = 1", "Draft × FP8 stacking: n = 2, one test missed"]],
  ["Open · not measured", ["Host CPU energy (the lookup proposer runs on the CPU)", "Diff-style edits, not whole-file rewrites", "FP8 quality at long context; calibrated scales; one GPU, one model size", "Predicting acceptance before running"]],
];
cols.forEach(([h, items], i) => {
  const x = MX + i * 4.05;
  T(s, h.toUpperCase(), { x, y: 1.75, w: 3.8, h: 0.55, fontSize: 11, bold: true, color: LT.muted, charSpacing: 1.5 });
  s.addText(items.map((t, k) => ({ text: t, options: { breakLine: k < items.length - 1, paraSpaceAfter: 12 } })),
    { isTextBox: true, x, y: 2.4, w: 3.75, h: 3.7, fontFace: "Arial", fontSize: 15, color: LT.ink, valign: "top", margin: 0 });
});
s.addNotes("50 s. Answer the rubric question in its own words. Established means measured, with a mechanism. Suggestive means a real signal on thin evidence; say the n. Open means not measured yet.");

// 12 ---- close
s = slide(true, "Next", "Next: a policy that picks the arrow", "Talk");
img(s, DECKFIG("map_final.png"), MX, 1.6, 7.0, "Two small maps: short edits and long context, with their measured arrows");
s.addText([
  { text: "On code edits, speculation cuts energy per edit to 0.27–0.60× with the same tests passing.", options: { breakLine: true, paraSpaceAfter: 10 } },
  { text: "The long-context penalty we reported was the attention kernel, not speculation.", options: { breakLine: true, paraSpaceAfter: 10 } },
  { text: "FP8 KV is the only lever with a quality bill, and it only pays at long context.", options: {} },
], { isTextBox: true, x: 8.1, y: 1.7, w: 4.53, h: 2.9, fontFace: "Arial", fontSize: 15, color: DK.ink, valign: "top", margin: 0 });
T(s, "Eval 3: an energy-aware policy over unmodified vLLM that picks the lever combination per request type, against stock vLLM, the best fixed setup and an oracle.",
  { x: 8.1, y: 4.65, w: 4.53, h: 1.4, fontSize: 16, bold: true, color: DK.ink });
limits(s, "Offline estimate: the oracle beats the best fixed setup by 7–13%, and the best fixed setup flips with the traffic mix. Most cells are products of measured ratios, not measurements.", 6.25, 0.6);
s.addNotes("40 s. Three sentences. Then: Eval 2 drew the map; Eval 3 picks the route. A policy over unmodified vLLM that chooses, per request type, the lever combination our two models say is cheapest, and checks itself against measured acceptance. The kernel result becomes a rule: never speculate on Triton at long context. Questions.");

// =====================================================================  APPENDIX
pres.addSection({ title: "Appendix" });
s = slide(true, "Backup · index", "Questions we expect, and where the answer is", "Appendix");
const qs = [
  ["Were the predictions too easy?", 2], ["What does the energy model actually predict?", 5], ["Isn't whole-file rewrite the best case for lookup?", 13],
  ["The lookup proposer runs on the CPU. Is that counted?", 1], ["What do the ± values mean?", 1], ["You moved the Triton threshold from 2× to 1.5×?", 6],
  ["Why do backends cost the same without speculation?", 8], ["Did you write a kernel or change vLLM?", 13], ["Is FP8 broken, or just uncalibrated?", 7],
  ["Does this generalise beyond one GPU and one model?", 13], ["How does this compare with published work?", 10], ["Do power caps save energy, or only clocks?", 9],
  ["Every number for every edit setting?", 3], ["Which problems changed with FP8?", 4],
];
const AIDX = { 1: 14, 2: 15, 3: 17, 4: 18, 5: 19, 6: 20, 7: 21, 8: 22, 9: 23, 10: 24, 11: 25, 12: 26, 13: 27, 14: 28 };   // A2 spans 15-16
qs.forEach(([q, k], i) => {
  const col = i < 7 ? 0 : 1, row = i % 7;
  const link = { slide: AIDX[k], tooltip: `A${k}` };
  T(s, [{ text: q, options: { color: DK.ink, hyperlink: link } }, { text: `   A${k}`, options: { color: DK.muted, bold: true, hyperlink: { slide: AIDX[k] } } }],
    { x: MX + col * 6.1, y: 1.75 + row * 0.62, w: 5.8, h: 0.5, fontSize: 15 });
});
s.addNotes("Index of backup slides. Each line links to its slide.");

// A1 method
s = slide(false, "Backup · A1", "How is energy measured, and what does pre-registration prove?", "Appendix"); back(s, 2);
const colText = (x, h, items) => {
  T(s, h.toUpperCase(), { x, y: 1.7, w: 5.7, h: 0.3, fontSize: 11, bold: true, color: LT.muted, charSpacing: 1.5 });
  s.addText(items.map((t, k) => ({ text: t, options: { breakLine: k < items.length - 1, paraSpaceAfter: 9 } })),
    { isTextBox: true, x, y: 2.1, w: 5.7, h: 4.1, fontFace: "Arial", fontSize: 14, color: LT.ink, valign: "top", margin: 0 });
};
colText(MX, "Energy measurement", [
  "NVML total-energy counter over the timed window; power sampled every 20 ms.",
  "Warm-up before timing; a fresh engine per unit; unit order shuffled; ratios paired within a repeat.",
  "GPU energy only: host CPU and DRAM are not counted, which matters for the CPU-side lookup proposer.",
  "± is the repeat-to-repeat 95% interval of one deterministic workload: measurement noise, not workload variety.",
  "Quality: pass rate on the 101 problems whose reference passes and original fails; paired sign test per problem.",
]);
colText(6.93, "Pre-registration and errata", [
  "Predictions derived from Eval 1 data by a script, checksummed and timestamped before the run; first committed after it.",
  "Six predictions (long-context FP8, stacking, boundary layers) added mid-run, when six E3 units existed; Eval 1 data only.",
  "A threshold moved between design and pre-registration: Triton ≥ 2× became ≥ 1.5× (measured 1.83×).",
  "The speculation model uses measured acceptance. The 0.97 'identical outputs' equals batch-1 vs batch-16 noise.",
  "Full list: docs/eval2/ERRATA.md.",
]);

// A2 tests and bounds
const PRED = S.predictions;
const NAME = {
  "E1-anchor-b1": "Model swap, decode energy", "E1-asym": "Prefill ÷ decode power", "E2-fp8-edit_b1": "FP8, short edits, batch 1", "E2-fp8-edit_b16": "FP8, short edits, batch 16",
  "E3b-fp8-ctx_b4_32k": "FP8, 32k × 4 †", "E3b-fp8-ctx_b16_16k": "FP8, 16k × 16 †", "E3b-stack-ctx_b4_32k": "Draft × FP8 stack error, 32k × 4 †",
  "E3b-stack-ctx_b16_16k": "Draft × FP8 stack error, 16k × 16 †", "E3b-clock-ctx_b16_16k": "+ 1545 MHz clock stack error, 16k × 16 †",
  "E2-ngram-accept": "Lookup k=4 acceptance", "E2-ngram-J": "Lookup k=4 J/token", "E2-draft2-J": "Draft k=2 J/token", "E2-draft4-J": "Draft k=4 J/token",
  "E2-lossless": "Lookup outputs identical to plain", "E3-triton-reproduces": "Triton draft, 32k × 4", "E3-flashinfer-fixes": "FlashInfer draft, 32k × 4",
  "E4-draft2-clk1545": "Draft k=2 + 1545 MHz", "E4-draft2-clk1800": "Draft k=2 + 1800 MHz", "E4-ngram4-clk1545": "Lookup k=4 + 1545 MHz", "E4-ngram4-clk1800": "Lookup k=4 + 1800 MHz",
  "E5-fp8-default-32k": "FP8 perplexity at 32k", "E5-fp8calc-32k": "Calibrated FP8 perplexity at 32k", "E5lite-skip-32k": "FP16 boundary layers: excess recovered †",
};
const fmt = (x) => (x === null || x === undefined ? "–" : (Math.abs(x) >= 10 ? x.toFixed(1) : x.toFixed(3)).replace("-", "−"));
s = slide(false, "Backup · A2", "Were the nine tests too easy?", "Appendix"); back(s, 10);
table(s, ["Two-sided test", "Predicted", "Measured", "Position in tolerance", "Verdict"],
  PRED.filter((p) => p.op === "within").map((p) => {
    const z = (p.measured - p.value) / p.tol, ok = p.verdict === "held";
    return [NAME[p.id], `${p.value} ± ${p.tol}`, fmt(p.measured), `${z >= 0 ? "+" : "−"}${Math.abs(z).toFixed(2)}`,
      { text: ok ? "held" : "missed", options: { color: ok ? LT.ink : "E34948", bold: !ok } }];
  }), { colW: [4.6, 1.8, 1.6, 2.4, 1.53], rowH: 0.36 });
limits(s, "† Added mid-run from Eval 1 data only. Position = (measured − predicted) ÷ tolerance; inside means |position| ≤ 1.", 5.75, 0.4);

s = slide(false, "Backup · A2 (continued)", "And the fourteen one-sided bounds?", "Appendix"); back(s, 10);
table(s, ["One-sided bound", "Bound", "Measured", "Met?"],
  PRED.filter((p) => p.op !== "within").map((p) => [NAME[p.id], `${p.op.replace(">=", "≥").replace("<=", "≤")} ${p.value}`, fmt(p.measured),
    p.verdict === "held" ? "met" : p.measured === null || p.measured === undefined ? "no data" : "not met"]), { colW: [6.0, 2.2, 2.0, 1.73], rowH: 0.29 });
limits(s, "Bounds are not counted as tests: most had 25–40% slack. Calibrated FP8 could not run (vLLM 0.32 removed on-the-fly scale calculation).", 6.35, 0.4);

// A3 every edit setting
s = slide(false, "Backup · A3", "Every number for every edit setting", "Appendix"); back(s, 4);
const cellsE2 = [["Plain decoding", "none_fp16kv"], ["FP8 KV", "none_fp8kv"], ["Draft k=2", "draft2_fp16kv"], ["Draft k=4", "draft4_fp16kv"],
  ["Lookup k=4", "ngram4_fp16kv"], ["Lookup k=4 + FP8", "ngram4_fp8kv"], ["Lookup k=8", "ngram8_fp16kv"]];
const passOf = (c) => { const u = PASS[`s5d/r1_${c}/edit_b1`]; return `${u.pass}/${u.n}`; };
table(s, ["Setting", "J/token b1", "J/token b16", "Speed b1", "Power b1", "Tokens/step", "J per edit b1", "J per edit b16", "Pass b1"],
  cellsE2.map(([n, c]) => [n, f2(e2(c, "J_ratio")), f2(e2(c, "J_ratio", "edit_b16")), f2(e2(c, "speed_ratio")) + "×", f2(e2(c, "power_ratio")),
    c.startsWith("none") ? "1" : f2(e2(c, "mean_accepted_len")), e2(c, "J_per_edit").toFixed(0), e2(c, "J_per_edit", "edit_b16").toFixed(1), passOf(c)]),
  { colW: [2.4, 1.15, 1.2, 1.1, 1.1, 1.2, 1.3, 1.38, 1.1], rowH: 0.42 });
limits(s, "Ratios vs plain decoding, same repeat, n = 3; all J/token 95% intervals within ±0.02. Batch-16 pass: 38–39 FP16, 29–30 FP8, 27–28 FP8 + lookup. Clock-locked cells: 38/101.", 5.55, 0.6);

// A4 FP8 flips
s = slide(false, "Backup · A4", "Which problems changed, and at batch 16?", "Appendix"); back(s, 6);
img(s, FIG("e5_paired_flips_deck.png"), MX, 1.65, 9.0, "Paired per-problem changes in passing tests versus plain decoding, batch 1");
limits(s, "Batch 1 against plain decoding, repeat 1 (pass counts are identical across repeats). Batch 16: FP8 11 lost / 2 gained (p ≈ 0.02); FP8 + lookup 13 / 2 (p ≈ 0.007); draft k=2 loses one problem.", 6.0, 0.6);

// A5 model
s = slide(false, "Backup · A5", "What does the energy model actually predict?", "Appendix"); back(s, 5);
img(s, FIG("e4_model_vs_measured_deck.png"), MX, 1.6, 4.6, "Model against measured energy ratio for four speculation settings");
s.addText([
  { text: "Calibration (Eval 1, chat, batch 1, draft k = 2): ", options: { bold: true } },
  { text: "acceptance 0.607 → per-token α 0.71 → 2.21 tokens per step; speed 0.954× → one draft-and-verify step costs 2.32 plain steps of time. A 0.5B draft step is 0.66× a 3B step in time (launch-latency bound) at 0.59× its power.", options: { breakLine: true, paraSpaceAfter: 10 } },
  { text: "Step cost: ", options: { bold: true } }, { text: "draft k=2: 1 + 2 × 0.66 × 0.59 ≈ 1.77 (unrounded constants); draft k=4: 2.55; lookup: 1.07 (proposer on the CPU).", options: { breakLine: true, paraSpaceAfter: 10 } },
  { text: "Implied by Eval 2 edits: ", options: { bold: true } }, { text: "1.77 (draft k=2), 2.83 (draft k=4), 1.15 (lookup k=4), 1.19 (lookup k=8): wider verification costs more.", options: { breakLine: true, paraSpaceAfter: 10 } },
  { text: "What it predicts: ", options: { bold: true } }, { text: "the energy, given acceptance. Draft k=4 beats k=2 only when α > 0.85.", options: {} },
], { isTextBox: true, x: 5.7, y: 1.7, w: 6.93, h: 4.4, fontFace: "Arial", fontSize: 14, color: LT.ink, valign: "top", margin: 0 });

// A6 long context
s = slide(false, "Backup · A6", "Long context: every number, and the moved threshold", "Appendix"); back(s, 7);
const e3r = (be, sp, ph) => { const d = S.e3[be][sp][ph].J_ratio; return `${f2(m(d))} ± ${f2(d.ci95)}`; };
table(s, ["J/token vs no speculation, same backend (n = 2)", "Triton 32k×4", "FlashInfer 32k×4", "Triton 16k×16", "FlashInfer 16k×16"],
  [["Draft k=2", e3r("TRITON_ATTN", "draft2", "ctx_b4_32k"), e3r("FLASHINFER", "draft2", "ctx_b4_32k"), e3r("TRITON_ATTN", "draft2", "ctx_b16_16k"), e3r("FLASHINFER", "draft2", "ctx_b16_16k")],
   ["Lookup k=4", e3r("TRITON_ATTN", "ngram4", "ctx_b4_32k"), e3r("FLASHINFER", "ngram4", "ctx_b4_32k"), e3r("TRITON_ATTN", "ngram4", "ctx_b16_16k"), e3r("FLASHINFER", "ngram4", "ctx_b16_16k")]],
  { colW: [4.33, 1.9, 1.9, 1.9, 1.9], rowH: 0.42 });
const e3b = (c, ph) => f2(m(S.e3b[c][ph].J_vs_stock));
table(s, ["J/token vs the Eval 1 setup (Triton, FP16, no speculation; n = 2)", "32k × 4", "16k × 16"],
  [["FP8 KV only", e3b("none_fp8kv", "ctx_b4_32k"), e3b("none_fp8kv", "ctx_b16_16k")], ["Draft k=2 (FlashInfer)", e3b("draft2_fp16kv", "ctx_b4_32k"), e3b("draft2_fp16kv", "ctx_b16_16k")],
   ["Draft k=2 + FP8", e3b("draft2_fp8kv", "ctx_b4_32k"), e3b("draft2_fp8kv", "ctx_b16_16k")], ["Draft k=2 + FP8 + 1545 MHz", e3b("draft2_fp8kv_clk1545", "ctx_b4_32k"), e3b("draft2_fp8kv_clk1545", "ctx_b16_16k")]],
  { y: 3.35, colW: [7.93, 2.0, 2.0], rowH: 0.4 });
limits(s, "Registered bounds: Triton draft at 32k × 4 ≥ 1.5× (the design draft said ≥ 2×; 1.83 ± 0.82 would miss it), FlashInfer ≤ 1.0×. FP8 at long context: bytes model predicted 0.783 / 0.698, measured 0.788 / 0.722. FP8 quality at long context untested.", 5.75, 0.75);

// A7 FP8
s = slide(false, "Backup · A7", "Is FP8 broken, or just uncalibrated?", "Appendix"); back(s, 6);
img(s, FIG("e9_fp8_quality_deck.png"), MX, 1.65, 7.4, "Perplexity increase for FP8 KV with and without FP16 boundary layers");
T(s, "Keeping layers 0, 1, 34 and 35 in FP16 recovers 97% of FP8's perplexity excess at 32k (predicted ≥ 50%; an even spread would give about 11%). The KV cache then holds 0.90× as many tokens as full FP8, confirming the setting applied.",
  { x: 8.4, y: 1.75, w: 4.23, h: 2.6, fontSize: 14 });
limits(s, "Unknown: vLLM 0.32 removed on-the-fly scale calculation, so only default scales were tested. Perplexity only; pass rate and energy of the boundary-layer variant are untested. Coder-3B on CPython code, not a replication of Eval 1's ×1.24 (different model and text).", 5.75, 0.75);

// A8 counters
s = slide(false, "Backup · A8", "What do the kernel counters show?", "Appendix"); back(s, 8);
img(s, FIG("e8_ncu_bound_deck.png"), MX, 1.6, 4.4, "Matrix-multiply kernels: memory against compute throughput");
const g = (u, r) => S.prof.ncu[u][r].gemm;
table(s, ["Nsight Compute, matrix multiplies", "Share of time", "Memory, % of peak", "Compute, % of peak"],
  [["Decode, batch 1", g("decode_b1_none", "decode_b1")], ["Decode, batch 16", g("decode_b16_none", "decode_b16")], ["Prefill, 2k tokens", g("prefill_2k_none", "prefill_2k")]]
    .map(([n, x]) => [n, `${Math.round(x.time_share * 100)}%`, `${Math.round(x.dram_pct)}%`, `${Math.round(x.sm_pct)}%`]),
  { x: 5.4, y: 1.7, w: 7.23, colW: [2.83, 1.4, 1.5, 1.5], rowH: 0.42 });
limits(s, "kernel_mha counted as attention: it is FlashInfer's XQA attention kernel (csrc/xqa/mha.cu in flashinfer-python 0.7.0.post1). Clock control off during profiling (boost up to 2,370 MHz). FlashInfer without speculation was not profiled, so why both backends cost the same without speculation is open; our claim is only that the speculation penalty sits in Triton's attention kernel.", 5.75, 0.75);

// A9 caps vs clocks
s = slide(false, "Backup · A9", "Do power caps save energy, or only clocks?", "Appendix"); back(s, 3);
img(s, DECKFIG("a9_cap_vs_clock.png"), MX, 1.6, 7.4, "Eval 1 data: power cap against locked clock, prefill and decode");
s.addText([
  { text: "Caps down to 300 W leave decode untouched (1.00–1.03): decode draws about 285 W and never reaches the cap. Prefill slows to 0.67×.", options: { breakLine: true, paraSpaceAfter: 10 } },
  { text: "A locked clock does act (Eval 1 data): 1800 MHz gives 0.85× energy at 0.93× speed; Eval 2 measured 0.86× on code edits.", options: { breakLine: true, paraSpaceAfter: 10 } },
  { text: "Decode energy per step = fixed cost + 291 pJ per byte moved (R² = 0.990, n = 54).", options: {} },
], { isTextBox: true, x: 8.4, y: 1.75, w: 4.23, h: 4.0, fontFace: "Arial", fontSize: 14, color: LT.ink, valign: "top", margin: 0 });
limits(s, "Re-analysis of Eval 1 data (Qwen2.5-3B, same GPU). A decode-only pool provisioned at measured p99 power would fit 2.0–3.4× more tokens per power budget: an upper bound.", 6.0, 0.6);

// A10-A12 literature
const lit = [
  ["Locked 1800 MHz (Eval 1 data): −20% power, −6.6% speed", "POLCA, Patel et al., ASPLOS 2024 (arXiv:2308.12908)", "“up to 20%” power reclaimed for “maximum up to 7%” loss", "Consistent: inside their range, other GPU"],
  ["Caps leave decode untouched; prefill slows", "Splitwise, Patel et al., ISCA 2024 (arXiv:2311.18677)", "token phase: “almost no latency impact when power capping”", "Consistent; we add energy and the reason"],
  ["Decode memory-bound, prefill compute-bound", "Fernandez et al. 2025 (arXiv:2504.17674)", "prefill compute-bound; decode memory-bound, under-uses the GPU", "Consistent; we measure it per kernel"],
  ["Draft speculation saves 34–41%; less at batch 16", "Same paper", "up to 29% saving at small batch; +26% energy at batch 128", "Consistent direction; our acceptance is higher"],
  ["Speed-up is not energy saving", "Dutta et al., EACL Findings 2026 (arXiv:2602.09113)", "saving tracks speed-up “more or less linearly”, slope per model; best 2.5× on HumanEval", "Consistent; we add the cause and a test check"],
  ["Lookup: 2.4–3.2× speed, same outcomes", "Yang et al. 2023, Inference with Reference (arXiv:2304.04487)", "copying from a reference: over 2× speed, identical output", "Consistent; we add energy (0.27–0.36×)"],
  ["Whole-file rewrite is the best case for copying", "EfficientEdit, Wang et al. 2025 (arXiv:2506.02780)", "up to 10.4× speed-up on CanItEdit with an edit-aware proposer", "Headroom over vLLM's lookup (3.2×)"],
  ["Triton attention 90% of time under speculation", "PyTorch blog 2025: vLLM V1 on AMD with Triton", "names the ~3-token speculative query case; path chosen by a heuristic", "Consistent with our hypothesis, not proof"],
  ["FlashInfer handles verification without penalty", "FlashInfer, Ye et al., MLSys 2025 (arXiv:2501.01005)", "28–30% lower long-context latency; load-balanced scheduling", "Extends; they don't test verification"],
  ["Default FP8 KV: ×1.24 perplexity at 32k, −7 edits", "KVTuner, Li et al. 2025 (arXiv:2502.04420)", "8-bit KV near lossless in most applications", "Differs: uncalibrated scales, 3B model"],
  ["4 boundary layers carry FP8's error", "Same paper", "sensitivity concentrated in a few layers (mid-stack for Llama-3.1-8B)", "Agrees on concentration, not on which layers"],
  ["FP8 energy follows bytes moved", "KIVI, Liu et al., ICML 2024 (arXiv:2402.02750)", "2-bit KV: 2.6× less memory, 2.35–3.47× throughput", "Not comparable: memory, not energy"],
  ["A cap doesn't cut decode energy here", "Samsi et al. 2023, From Words to Watts (arXiv:2310.03003)", "A100, batch 64: 250 → 175 W cap saves 23% energy", "Apparent contradiction: their cap binds, ours doesn't"],
  ["Eval 3 policy idea", "TurboSpec (arXiv:2406.14066); DynamoLLM, HPCA 2025 (arXiv:2408.00741)", "speculation length for goodput; instances and frequency for energy", "Prior art to position against"],
];
[[0, 5], [5, 10], [10, 14]].forEach(([a, b], k) => {
  s = slide(false, `Backup · A${10 + k}`, `How does this compare with published work? (${k + 1} of 3)`, "Appendix"); back(s, 12);
  table(s, ["Our finding", "Published work", "Their claim", "Verdict"], lit.slice(a, b), { colW: [3.0, 3.25, 3.35, 2.33], align: ["left", "left", "left", "left"] });
  if (k === 2) limits(s, "POLCA, Splitwise and Dutta et al. were re-checked against the full PDF text on 2026-11-17; the other rows rest on our reading of abstracts and papers. EAGLE/Medusa acceptance and ML.ENERGY per-token numbers were not verified and are not used.", 6.0, 0.6);
  s.addNotes("Before presenting, each presenter should open the papers they cite on these three slides.");
});

// A13 threats
s = slide(false, "Backup · A13", "Threats to validity, and how we answer them", "Appendix"); back(s, 11);
table(s, ["Threat", "Answer"], [
  ["Best-case workload", "Whole-file rewrites favour lookup. On chat, lookup acceptance was 3% and it cost energy. Diff-style edits are on the Eval 3 list."],
  ["GPU energy only", "The lookup proposer runs on the CPU. The GPU saves 395 J per edit; a CPU core at tens of watts for a shorter run can't close that. RAPL is on the Eval 3 list."],
  ["Thin cells", "All E3 and E3b cells are n = 2 and E2b is n = 1; the headline uses 16k × 16, where the intervals are tighter."],
  ["What ± means", "Repeat noise on one deterministic workload. Quality uses a paired sign test over problems, never pooled repeats."],
  ["One GPU, one model, unmodified vLLM", "The models are in bytes and steps, so they make testable predictions for other sizes; untested so far."],
  ["Uncalibrated FP8", "vLLM 0.32 removed on-the-fly scale calculation; calibrated scales are the first FP8 test for Eval 3."],
], { colW: [3.2, 8.73], align: ["left", "left"], fontSize: 14, rowH: 0.62 });

// A14 Eval 3
s = slide(false, "Backup · A14", "What will Eval 3 build?", "Appendix"); back(s, 12);
[["Predict", "J ratio = step cost ÷ expected accepted length × bytes factor (batch × context). Batch is an input: routing splits traffic."],
 ["Choose", "The cheapest lever combination per request type under a latency bound and quality rules (no speculation on Triton at long context; FP8 only where KV bytes matter)."],
 ["Act", "v1: one engine profile per time window; the clock, set per window, spends spare speed against the latency target. Our constants assume the GPU alone."],
 ["Correct", "If accepted length falls below the step cost, that request type falls back to plain decoding."]].forEach(([h, b], i) => {
  const x = MX + i * 3.03;
  T(s, h.toUpperCase(), { x, y: 1.7, w: 2.8, h: 0.3, fontSize: 11, bold: true, color: LT.muted, charSpacing: 1.5 });
  T(s, b, { x, y: 2.05, w: 2.8, h: 1.9, fontSize: 14 });
});
const HR = JSON.parse(fs.readFileSync(path.join(ROOT, "docs/eval2/a8_headroom.json"), "utf8")).mixes;
table(s, ["Mix, as shares of baseline energy (edits / chat b1 / chat b16 / long ctx)", "Per-type oracle", "Fixed lookup + 1545 MHz", "Fixed draft + 1545 MHz", "Oracle gain"],
  HR.map((h) => [h.mix, f2(h.oracle), f2(h.fixed_lookup), f2(h.fixed_draft), `${Math.round(h.gain * 100)}%`])
    .map((r) => r.map((c, j) => (j === 0 ? c : { text: c, options: { italic: true, color: LT.ink2 } }))),
  { y: 4.1, colW: [4.73, 1.8, 1.9, 1.9, 1.6], rowH: 0.38 });
limits(s, "Estimates in italic: most cells multiply measured ratios (chat from Eval 1). Clock-switch time is unmeasured. Evaluation: stock vLLM vs best fixed setup vs policy vs oracle on a mixed trace at equal total load, n ≥ 3.", 5.9, 0.6);

(async () => {
  await pres.writeFile({ fileName: OUT });
  const { applyTheme } = require(path.join(process.env.PPTX_SKILL, "scripts/apply_theme.js"));
  await applyTheme(OUT, THEME);
  console.log("wrote", path.relative(ROOT, OUT));
})();
