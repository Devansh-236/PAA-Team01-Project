// Build the Eval 2 deck: node analysis/build_eval2_deck.js [path/to/node_modules]
// Figures come from analysis/e_figs.py (figures/eval2/e*.png); numbers from results/rtxpro6000_g4_eval2/summary_eval2.md.
const path = require("path");
const fs = require("fs");
const NM = process.argv[2] || "";
const pptxgen = require(NM ? path.join(NM, "pptxgenjs") : "pptxgenjs");
const ROOT = path.dirname(__dirname);
const FIG = (n) => path.join(ROOT, "figures", "eval2", n);
const OUT = path.join(ROOT, "Team01_Evaluation2.pptx");

const THEME = {
  name: "Team01 Eval2",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "0B0B0B", lt1: "FFFFFF", dk2: "18212B", lt2: "FCFCFB",
    accent1: "2A78D6", accent2: "EB6834", accent3: "1BAF7A", accent4: "EDA100", accent5: "52514E", accent6: "8A8984",
    hlink: "2A78D6", folHlink: "6250D6",
  },
};
const W = 13.333, H = 7.5, MX = 0.6;

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
pres.title = "Team01 Evaluation 2: Joules per code edit";
pres.author = "Team01";
pres.subject = "Programming AI Accelerators, Evaluation 2";
pres.company = "Team01";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;

// ---------- layouts ----------
const footer = (dark) => [
  { text: { text: "Team01 · Programming AI Accelerators · Evaluation 2", options: { x: MX, y: 7.05, w: 8, h: 0.3, fontSize: 10, color: dark ? C.background2 : C.accent6, margin: 0 } } },
];
pres.defineSlideMaster({
  title: "TITLE_DARK", background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: MX, y: 1.7, w: 12.1, h: 1.5, fontSize: 44, bold: true, color: C.background1, fontFace: THEME.headFontFace, valign: "bottom", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: MX, y: 3.4, w: 11.5, h: 1.2, fontSize: 20, color: C.background2, valign: "top", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT", background: { color: C.background2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: MX, y: 0.32, w: 12.1, h: 0.95, fontSize: 28, bold: true, color: C.text1, fontFace: THEME.headFontFace, valign: "middle", align: "left", margin: 0 }, text: "" } },
    ...footer(false),
  ],
  slideNumber: { x: 12.2, y: 7.05, w: 0.5, h: 0.3, fontSize: 10, color: C.accent6, align: "right" },
});
pres.defineSlideMaster({
  title: "SECTION_DARK", background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: MX, y: 2.6, w: 12.1, h: 1.2, fontSize: 40, bold: true, color: C.background1, fontFace: THEME.headFontFace, align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: MX, y: 3.9, w: 11.5, h: 1.2, fontSize: 18, color: C.background2, valign: "top", margin: 0 }, text: "" } },
  ],
  slideNumber: { x: 12.2, y: 7.05, w: 0.5, h: 0.3, fontSize: 10, color: C.background2, align: "right" },
});

// ---------- helpers ----------
function pngSize(file) {
  const b = fs.readFileSync(file);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };
}
function fig(slide, name, x, y, w, h, alt) {          // fit inside the box, keep aspect, top-left anchored
  if (/^e\d/.test(name)) name = name.replace(".png", "_deck.png");   // deck copies carry no figure title
  const s = pngSize(FIG(name)), r = s.w / s.h;
  let ww = w, hh = w / r;
  if (hh > h) { hh = h; ww = h * r; }
  slide.addImage({ path: FIG(name), x, y, w: ww, h: hh, altText: alt, objectName: name });
  return { w: ww, h: hh };
}
const shadow = () => ({ type: "outer", color: "000000", opacity: 0.12, blur: 6, offset: 2, angle: 90 });
function card(slide, x, y, w, h, name) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: C.background1 }, line: { color: "E6E5E1", width: 0.75 }, shadow: shadow(), objectName: name });
}
function text(slide, t, o) { slide.addText(t, Object.assign({ isTextBox: true, fontSize: 15, color: C.text1, valign: "top", margin: 0 }, o)); }
// The research motif: every result slide carries the same "predicted -> measured" card in the same place.
function predCard(slide, x, y, w, rows, name) {
  const rh = (r) => (r.note ? 1.45 : 1.2);
  const h = 0.6 + rows.reduce((a, r) => a + rh(r), 0);
  card(slide, x, y, w, h, name);
  text(slide, "WRITTEN BEFORE THE RUN", { x: x + 0.25, y: y + 0.2, w: w - 0.5, h: 0.3, fontSize: 11, bold: true, color: C.accent6, charSpacing: 1 });
  let yy = y + 0.6;
  rows.forEach((r, i) => {
    const half = (w - 0.5) / 2, test = r.kind === "test", ok = r.verdict === "held";
    const chip = test ? (ok ? "✓ test held" : "✗ test missed") : "bound met";
    text(slide, r.what, { x: x + 0.25, y: yy, w: w - 1.65, h: 0.3, fontSize: 12, color: C.accent5 });
    slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: x + w - 1.4, y: yy + 0.01, w: 1.15, h: 0.27, rectRadius: 0.06,
      fill: { color: test ? (ok ? C.accent3 : C.accent2) : C.background1 }, line: test ? { type: "none" } : { color: C.accent6, width: 1 }, objectName: `${name}_chip${i}` });
    text(slide, chip, { x: x + w - 1.4, y: yy + 0.01, w: 1.15, h: 0.27, fontSize: 11, bold: true, color: test ? C.background1 : C.accent5, align: "center", valign: "middle" });
    [["predicted", r.pred], ["measured", r.meas]].forEach(([lab, v], k) => {
      text(slide, lab, { x: x + 0.25 + k * half, y: yy + 0.36, w: half, h: 0.25, fontSize: 11, color: C.accent6 });
      text(slide, v, { x: x + 0.25 + k * half, y: yy + 0.6, w: half, h: 0.4, fontSize: 18, bold: true, color: C.text1, fontFace: THEME.headFontFace });
    });
    if (r.note) text(slide, r.note, { x: x + 0.25, y: yy + 1.02, w: w - 0.5, h: 0.3, fontSize: 11, color: C.accent2 });
    yy += rh(r);
  });
  return h;
}
function takeaway(slide, main, sub, y) {
  text(slide, main, { x: MX, y, w: 12.1, h: 0.5, fontSize: 18, bold: true, color: C.text1 });
  if (sub) text(slide, sub, { x: MX, y: y + 0.55, w: 12.1, h: 0.75, fontSize: 14, color: C.accent5 });
}
function bullets(slide, items, o) {
  slide.addText(items.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < items.length - 1, paraSpaceAfter: 6 } })),
    Object.assign({ isTextBox: true, fontSize: 15, color: C.text1, valign: "top", margin: 0 }, o));
}
const add = (master, section) => pres.addSlide({ masterName: master, sectionTitle: section });

// =====================================================================
pres.addSection({ title: "Talk" });

// 1 ---- title
let s = add("TITLE_DARK", "Talk");
s.addText("Joules per code edit: 544 → 148", { placeholder: "title" });
s.addText("Energy per token is watts ÷ speed. Each decode lever is an arrow on that plane, and its direction tells you in advance when it pays and when it backfires.", { placeholder: "body" });
text(s, "One request at a time, Qwen2.5-Coder-3B on an RTX PRO 6000 (Blackwell). At batch 16: 102 → 38.5 J.", { x: MX, y: 4.75, w: 11.5, h: 0.4, fontSize: 15, color: C.accent6 });
text(s, "Devansh Varshney · Aryan Chaudhary · Paarth Jindal", { x: MX, y: 6.0, w: 9, h: 0.4, fontSize: 16, color: C.background1 });
text(s, "Team01 · Programming AI Accelerators · Evaluation 2 · github.com/Devansh-236/PAA-Team01-Project", { x: MX, y: 6.45, w: 12, h: 0.35, fontSize: 12, color: C.background2 });
s.addNotes("30 s. Say the thesis once: energy per token is watts divided by speed; every lever moves the point on that plane. Eval 1 measured the levers on chat prompts. Today: code edits, with a correctness test for every output. Headline: a code edit drops from 544 J to 148 J of GPU energy with prompt-lookup speculation, with the same tests passing.");

// 2 ---- what we built
s = add("CONTENT", "Talk");
s.addText("What we built: an energy benchmark for code edits, with tests", { placeholder: "title" });
const steps = [
  ["Workloads", "CanItEdit: 105 code edits with tests. CPython code as 16k–32k context."],
  ["Serving", "vLLM 0.32, unmodified. Qwen2.5-Coder-3B + 0.5B draft. RTX PRO 6000, 600 W."],
  ["Energy", "NVML energy counter, 20 ms power samples. Fresh engine per unit, shuffled, paired."],
  ["Quality", "Every generated edit run against its tests: pass rate, paired per problem."],
  ["Analysis", "Script grades 23 predictions written before the run. Nsight Compute + Systems."],
];
steps.forEach(([h, b], i) => {
  const x = MX + i * 2.47;
  card(s, x, 1.55, 2.2, 2.2, `step${i}`);
  text(s, h, { x: x + 0.2, y: 1.72, w: 1.8, h: 0.4, fontSize: 17, bold: true, color: C.accent1 });
  text(s, b, { x: x + 0.2, y: 2.15, w: 1.85, h: 1.5, fontSize: 13, color: C.text1 });
  if (i < steps.length - 1) s.addShape(pres.shapes.RIGHT_TRIANGLE, { x: x + 2.27, y: 2.52, w: 0.15, h: 0.26, rotate: 0, fill: { color: C.accent6 }, line: { type: "none" }, flipH: false, objectName: `arrow${i}` });
});
[["8", "experiment stages"], ["5.4 h", "of GPU time, 52 compute units"], ["54", "unit tests, dry run on fakes"], ["23", "predictions graded by script"]].forEach(([n, l], i) => {
  const x = MX + i * 3.1;
  text(s, n, { x, y: 4.15, w: 2.9, h: 0.8, fontSize: 44, bold: true, color: C.text1, fontFace: THEME.headFontFace });
  text(s, l, { x, y: 4.95, w: 2.9, h: 0.35, fontSize: 14, color: C.accent5 });
});
text(s, [
  { text: "Our code is the harness, the workloads, the quality metric and the analysis; vLLM itself is unmodified. ", options: {} },
  { text: "Model swap check: Coder-3B ÷ Qwen2.5-3B decode energy = 0.999×", options: { bold: true } },
  { text: ", so the Eval 1 results carry over to the coding model.", options: {} },
], { x: MX, y: 5.75, w: 12.1, h: 0.8, fontSize: 15 });
s.addNotes("45 s. vLLM is unmodified: our contribution is the measurement harness, the code-edit workload with tests, the quality metric and the analysis that grades predictions. We swapped to the Coder model; it has identical shapes, and decode energy matched the old model to 0.999, so everything from Eval 1 still applies.");

// 3 ---- plane + lever definition
s = add("CONTENT", "Talk");
s.addText("One picture holds every result; a lever moves the point", { placeholder: "title" });
fig(s, "e1_plane_levers.png", MX, 1.4, 7.7, 5.4, "Power-speed plane with iso-energy rays and one arrow per lever");
card(s, 8.6, 1.45, 4.15, 3.25, "leverCard");
text(s, "J/token = power ÷ speed", { x: 8.85, y: 1.6, w: 3.7, h: 0.4, fontSize: 18, bold: true, fontFace: THEME.headFontFace });
const levers = [["Speculation", "more tokens per step"], ["FP8 KV cache", "fewer bytes per step (long context)"], ["Locked SM clock", "less power, slower steps"], ["Power cap", "nothing: decode never reaches it"]];
levers.forEach(([a, b], i) => {
  text(s, [{ text: a, options: { bold: true } }, { text: "  " + b, options: { color: C.accent5 } }], { x: 8.85, y: 2.15 + i * 0.6, w: 3.75, h: 0.55, fontSize: 14 });
});
card(s, 8.6, 4.9, 4.15, 1.85, "notLeverCard");
text(s, "Not levers", { x: 8.85, y: 5.02, w: 3.7, h: 0.35, fontSize: 15, bold: true });
text(s, [
  { text: "Attention backend: ", options: { bold: true } }, { text: "a guard. Same cost without speculation.", options: { breakLine: true } },
  { text: "Batch size: ", options: { bold: true } }, { text: "the operating point and the largest effect; compare levers at a fixed batch.", options: {} },
], { x: 8.85, y: 5.4, w: 3.75, h: 1.3, fontSize: 13, color: C.text1 });
s.addNotes("50 s. Teach the plane once; it returns on slides 10 and 12. x is speed, y is power, both relative to plain decoding. Energy per token is power over speed, so lines of equal energy are rays from the origin. A lever is a setting that moves the point: speculation moves it right, clock locking moves it down, FP8 only moves it right at long context. The orange arrow is what happened in Eval 1 at long context: speculation on the wrong attention kernel moves the point left, so it costs energy. The backend is a guard, not a lever. Batch size is the operating point; it is the biggest effect in the data, so we always compare levers at a fixed batch.");

// 4 ---- predictions first
s = add("CONTENT", "Talk");
s.addText("We wrote the numbers down first, from two simple models", { placeholder: "title" });
card(s, MX, 1.5, 5.9, 1.7, "bytesModel");
text(s, "Bytes moved (FP8 KV, model swap)", { x: MX + 0.3, y: 1.65, w: 5.4, h: 0.35, fontSize: 15, bold: true, color: C.accent5 });
text(s, "J ratio = (W + KV/2) ÷ (W + KV)", { x: MX + 0.3, y: 2.1, w: 5.4, h: 0.5, fontSize: 24, bold: true, fontFace: THEME.headFontFace });
text(s, "W = 6.17 GB of weights read every step; KV = batch × context × 36.9 KB", { x: MX + 0.3, y: 2.65, w: 5.4, h: 0.4, fontSize: 12, color: C.accent5 });
card(s, 6.85, 1.5, 5.9, 1.7, "specModel");
text(s, "Speculation (calibrated on Eval 1 chat)", { x: 7.15, y: 1.65, w: 5.4, h: 0.35, fontSize: 15, bold: true, color: C.accent5 });
text(s, "J ratio = step cost ÷ tokens accepted per step", { x: 7.15, y: 2.1, w: 5.5, h: 0.5, fontSize: 19, bold: true, fontFace: THEME.headFontFace });
text(s, "step cost: n-gram 1.07, draft k=2 1.77, draft k=4 2.55 plain decode steps", { x: 7.15, y: 2.65, w: 5.4, h: 0.4, fontSize: 12, color: C.accent5 });
text(s, "The 9 two-sided tests (a value ± a tolerance)", { x: MX, y: 3.55, w: 8, h: 0.4, fontSize: 17, bold: true });
const tests = [["model swap", 1], ["power ratio", 1], ["FP8, edits b1", 1], ["FP8, edits b16", 0], ["FP8, 32k", 1], ["FP8, 16k", 1], ["stack, 32k", 1], ["stack, 16k", 0], ["stack + clock", 1]];
tests.forEach(([l, ok], i) => {
  const x = MX + i * 1.36;
  s.addShape(pres.shapes.OVAL, { x: x + 0.38, y: 4.05, w: 0.5, h: 0.5, fill: { color: ok ? C.accent3 : C.background1 }, line: { color: ok ? C.accent3 : C.accent2, width: 2.5 }, objectName: `test${i}` });
  text(s, ok ? "✓" : "✗", { x: x + 0.38, y: 4.05, w: 0.5, h: 0.5, fontSize: 18, bold: true, align: "center", valign: "middle", color: ok ? C.background1 : C.accent2 });
  text(s, l, { x, y: 4.62, w: 1.26, h: 0.5, fontSize: 11, align: "center", color: C.accent5 });
});
text(s, "← added mid-run, from Eval 1 data only →", { x: MX + 4 * 1.36, y: 5.0, w: 5 * 1.36, h: 0.25, fontSize: 11, align: "center", color: C.accent6 });
text(s, [{ text: "7 held, 2 missed. ", options: { bold: true } }, { text: "The other 14 predictions were one-sided bounds (13 held, 1 untestable); they are in the backup, not counted as tests.", options: {} }],
  { x: MX, y: 5.4, w: 12.1, h: 0.45, fontSize: 15 });
text(s, "Honest limits: checksummed and timestamped before the run but committed after it (self-attested); 6 predictions added mid-run from Eval 1 data only. All listed in docs/eval2/ERRATA.md.",
  { x: MX, y: 5.9, w: 12.1, h: 0.7, fontSize: 13, color: C.accent5 });
s.addNotes("40 s. Say the weaknesses first; it buys trust for the rest. Two models: energy follows bytes moved, and speculation energy is step cost over tokens accepted per step. Of 23 predictions, only 9 are sharp tests with a tolerance; 7 held and 2 missed. The rest were loose bounds, so we don't count them. The predictions were checksummed before the run but committed after, so this is self-attested.");

// 5 ---- finding 1
s = add("CONTENT", "Talk");
s.addText("Finding 1: speculation cuts the energy of a code edit up to 3.7×", { placeholder: "title" });
fig(s, "e3_j_per_edit.png", MX, 1.5, 8.4, 3.3, "Bar chart of GPU energy per code edit by configuration at batch 1 and batch 16");
predCard(s, 9.3, 1.45, 3.45, [{ what: "n-gram k=4 J/token", pred: "≤ 0.60×", meas: "0.36×", verdict: "held", kind: "bound" }, { what: "n-gram acceptance", pred: "≥ 0.5", meas: "0.56", verdict: "held", kind: "bound" }], "pc5");
takeaway(s, "Edits copy their input, so prompt lookup guesses long runs for free.", "Best case for lookup: CanItEdit asks for whole-file rewrites. Batching and speculation stack: 544 J → 102 J at batch 16 → 38.5 J with n-gram k=8.", 5.25);
s.addNotes("65 s. Bars are GPU energy per edit, three repeats. Prompt lookup with k=8 takes an edit from 544 to 148 J. Why: the output of an edit copies most of the input file, so lookup proposes long runs that get accepted. At batch 16 the savings shrink, as we predicted, because batching already shares the weight reads, but the two still stack: 102 J batched, 38.5 J batched with lookup. Say the caveat: whole-file rewrites are the best case for lookup.");

// 6 ---- model
s = add("CONTENT", "Talk");
s.addText("Why: step cost ÷ tokens accepted explains the savings", { placeholder: "title" });
fig(s, "e4_model_vs_measured.png", MX, 1.4, 5.2, 5.4, "Scatter of model-predicted vs measured energy ratio for four speculation settings");
card(s, 6.3, 1.5, 6.45, 2.0, "breakEven");
text(s, "Break-even: speculation pays when tokens accepted per step exceed the step cost", { x: 6.55, y: 1.65, w: 6.0, h: 0.6, fontSize: 15, bold: true });
[["n-gram", "1.07"], ["draft k=2", "1.77"], ["draft k=4", "2.55"]].forEach(([a, b], i) => {
  text(s, b, { x: 6.55 + i * 2.0, y: 2.3, w: 1.9, h: 0.6, fontSize: 30, bold: true, color: i ? C.accent2 : C.accent1, fontFace: THEME.headFontFace });
  text(s, a, { x: 6.55 + i * 2.0, y: 2.9, w: 1.9, h: 0.35, fontSize: 13, color: C.accent5 });
});
bullets(s, [
  "Exact where it was calibrated (draft k=2); 7–11% low as the verify pass widens.",
  "Limit: it takes measured acceptance as input; it does not predict acceptance.",
], { x: 6.3, y: 3.85, w: 6.45, h: 1.6, fontSize: 16 });
text(s, "Draft k=4 is slower than k=2 (1.08× vs 1.29×) yet no worse in energy: speed and energy optimise differently.", { x: 6.3, y: 5.5, w: 6.45, h: 0.9, fontSize: 14, color: C.accent5 });
s.addNotes("60 s. The model is one line: energy ratio equals step cost over tokens accepted per step. The step cost comes from Eval 1 chat data. Given the measured acceptance it reproduces draft k=2 exactly, and it is 7 to 11 percent low for wider verification, because a verify step that checks 5 to 9 tokens costs more than the constant we calibrated. Draft k=4 is the speed-versus-energy lesson: slower than k=2, yet no worse in energy, because it runs at lower power. Be clear: the model needs acceptance as an input.");

// 7 ---- quality
s = add("CONTENT", "Talk");
s.addText("Faster and cheaper with the same answers; FP8 is the exception", { placeholder: "title" });
fig(s, "e5_paired_flips.png", MX, 1.5, 8.4, 3.6, "Paired per-problem changes in passing tests versus plain decoding");
predCard(s, 9.3, 1.45, 3.45, [{ what: "FP8 J/token, batch 1", pred: "1.00 ± 0.03", meas: "0.996", verdict: "held", kind: "test" }, { what: "FP8 J/token, batch 16", pred: "0.975 ± 0.03", meas: "1.006", verdict: "missed", kind: "test" }], "pc7");
takeaway(s, "At batch 1, speculation and a locked clock leave the same 38 of 101 edits passing.", "FP8 KV: 9 lost, 2 gained (sign test p ≈ 0.07); 11 lost, 2 gained at batch 16 (p ≈ 0.02); and no energy saved at this context. At batch 16, speculation stays within one problem.", 5.25);
s.addNotes("55 s. Every output was run against its tests. At batch 1, 38 of 101 pass with plain decoding, and it is the same 38 with any speculation setting or a locked clock: those levers are free. At batch 16 the baseline passes 39 and speculation stays within one problem. FP8 KV with vLLM's default scales loses 9 and gains 2 at batch 1, and 11 versus 2 at batch 16, p about 0.02 on a paired sign test. And at this short context FP8 saved no energy at all, exactly as the bytes model said: the KV cache is under 1% of the bytes moved.");

// 8 ---- Triton vs FlashInfer
s = add("CONTENT", "Talk");
s.addText("Finding 2: the long-context penalty was the kernel, not speculation", { placeholder: "title" });
fig(s, "e6_triton_vs_flashinfer.png", MX, 1.5, 8.4, 3.4, "Bars of energy per token with speculation on Triton vs FlashInfer at long context");
predCard(s, 9.3, 1.45, 3.45, [{ what: "FlashInfer, draft, 32k×4", pred: "≤ 1.0×", meas: "0.72×", verdict: "held", kind: "bound" }, { what: "Triton, draft, 32k×4", pred: "≥ 1.5×", meas: "1.83×", verdict: "held", kind: "bound", note: "design draft said ≥ 2×; interval ±0.82 (n = 2)" }], "pc8");
takeaway(s, "At 16k × 16, a draft model costs 1.15× on Triton and saves on FlashInfer (0.75×).", "Without speculation the two backends cost the same (1.00). All cells n = 2. We pinned Triton in Eval 1 and 2 to keep the backend fixed across FP16 and FP8; vLLM's own default here was not measured.", 5.25);
s.addNotes("65 s. Ask the room first: at 16k context, does a draft model save or cost energy? Question: is the Eval 1 long-context penalty a property of speculation? Hypothesis: speculation's verify step sends several queries per sequence to the attention kernel, and Triton's path for that case is slow. Prediction: on FlashInfer the penalty disappears. It did: 1.15 versus 0.75 at 16k by 16, where the intervals are tighter. Every cell here has two repeats; at 32k by 4 the intervals are wide. Say why Triton: we pinned it in Eval 1 because vLLM silently switched backends between FP16 and FP8.");

// 9 ---- mechanism
s = add("CONTENT", "Talk");
s.addText("Mechanism: where the GPU time went", { placeholder: "title" });
fig(s, "e7_kernel_time.png", MX, 1.5, 8.4, 2.9, "Stacked bars of GPU kernel time by class for three long-context configurations");
fig(s, "e8_ncu_bound.png", 9.3, 1.4, 3.45, 3.4, "GEMM kernels memory vs compute throughput for decode and prefill");
takeaway(s, "With a draft model, Triton's attention takes 90% of GPU time; FlashInfer's takes 8%.", "Right: decode GEMMs use 76–86% of memory bandwidth and at most 25% of compute; prefill is the reverse (predicted, now measured per kernel). Which path Triton takes for verify queries is the Eval 3 question.", 5.25);
s.addNotes("55 s. Nsight Systems at 32k by 4. Without speculation, attention is 41 percent of kernel time on Triton. Add a draft model and it jumps to 90 percent. FlashInfer with the same draft model spends 8 percent in attention. On the right, Nsight Compute counters for the matrix multiplies: decode reads memory at 76 to 86 percent of peak while compute sits at 4 to 25 percent; prefill is the opposite. Eval 1 inferred this from power; now it's measured per kernel.");

// 10 ---- trade-offs
s = add("CONTENT", "Talk");
s.addText("Trade-offs: the levers stack, and the plane shows the price", { placeholder: "title" });
fig(s, "e2_plane_all.png", MX, 1.4, 7.7, 5.4, "Every measured configuration placed on the power-speed plane");
const tradeoffs = [
  ["n-gram × clock", "multiply within 2%: 0.30× energy at 1.95× speed (n = 3)"],
  ["draft × clock", "7–9% better than multiplying: draft steps are limited by kernel launches, not the clock"],
  ["long context", "draft + FP8 + 1545 MHz: 0.50× energy at 1.2× speed (n = 2); FP8 quality at long context is untested"],
  ["one miss", "draft × FP8 at 16k: +14% off multiplicative (n = 2, noisy acceptance)"],
];
tradeoffs.forEach(([a, b], i) => {
  card(s, 8.6, 1.45 + i * 1.35, 4.15, 1.2, `trade${i}`);
  text(s, a, { x: 8.85, y: 1.57 + i * 1.35, w: 3.7, h: 0.32, fontSize: 15, bold: true, color: i === 3 ? C.accent2 : C.text1 });
  text(s, b, { x: 8.85, y: 1.9 + i * 1.35, w: 3.75, h: 0.7, fontSize: 13, color: C.accent5 });
});
s.addNotes("60 s. The plane, now filled with every measured point. Locking the clock moves points down; n-gram moves them far right; together they multiply almost exactly. The draft model does better than multiplying under a locked clock, because its steps are bound by launch latency, which the clock doesn't slow. Hollow squares are long context against the Eval 1 configuration: the full stack halves energy and is still faster. One stacking prediction missed, at two repeats.");

// 11 ---- what remains
s = add("CONTENT", "Talk");
s.addText("What remains to be established", { placeholder: "title" });
const cols = [
  ["Established", C.accent3, ["Speculation cuts edit energy to 0.27–0.60× with the same tests passing", "The long-context penalty is the attention kernel under verification", "FP8 energy follows bytes moved; it pays only at long context", "Decode is memory-bound, prefill compute-bound (kernel counters)"]],
  ["Suggestive", C.accent4, ["FP8's error sits in 4 boundary layers: perplexity only, strongest at 32k", "Edits with a 16k shared repo context still save (0.36×): n = 1", "Draft × FP8 stacking: n = 2, one test missed"]],
  ["Open", C.accent2, ["Host CPU energy (the n-gram proposer runs on the CPU)", "Diff-style edits, not whole-file rewrites", "Calibrated FP8 scales; one GPU, one model size", "Predicting acceptance before running"]],
];
cols.forEach(([h, col, items], i) => {
  const x = MX + i * 4.1;
  card(s, x, 1.5, 3.85, 4.1, `col${i}`);
  s.addShape(pres.shapes.OVAL, { x: x + 0.25, y: 1.72, w: 0.28, h: 0.28, fill: { color: col }, line: { type: "none" }, objectName: `dot${i}` });
  text(s, h, { x: x + 0.65, y: 1.66, w: 3, h: 0.4, fontSize: 18, bold: true });
  bullets(s, items, { x: x + 0.25, y: 2.25, w: 3.4, h: 3.25, fontSize: 14 });
});
text(s, [{ text: "Eval 3: ", options: { bold: true } }, { text: "a policy that picks the lever combination per request type, and a look at Triton's verify path, compared against stock vLLM. Which one leads is decided after a 1-day code read.", options: {} }],
  { x: MX, y: 5.9, w: 12.1, h: 0.8, fontSize: 15 });
s.addNotes("55 s. Answer the rubric question in its own words. Established: four things, each with a measurement and a mechanism. Suggestive: real signals with thin evidence; say the n. Open: what we'd need to claim more. Then one line on Eval 3.");

// 12 ---- takeaway
s = add("TITLE_DARK", "Talk");
s.addText("Takeaway", { placeholder: "title" });
s.addText([
  { text: "1. On code edits, speculation cuts energy per edit to 0.27–0.60× with the same tests passing.", options: { breakLine: true } },
  { text: "2. The long-context penalty we reported was the attention kernel, not speculation.", options: { breakLine: true } },
  { text: "3. FP8 KV is the only lever with a quality bill, and it only pays at long context.", options: {} },
], { placeholder: "body" });
text(s, "Questions?   ·   github.com/Devansh-236/PAA-Team01-Project", { x: MX, y: 6.2, w: 12, h: 0.5, fontSize: 18, color: C.background1 });
s.addNotes("20 s. Three sentences, one breath, stop. Then questions.");

// =====================================================================
pres.addSection({ title: "Appendix" });
s = add("SECTION_DARK", "Appendix");
s.addText("Appendix", { placeholder: "title" });
s.addText("Method, full tables, the models, literature comparison, threats to validity, and the Eval 3 plan.", { placeholder: "body" });

// A1 method
s = add("CONTENT", "Appendix");
s.addText("A1 · How we measure, and what pre-registration proves", { placeholder: "title" });
card(s, MX, 1.5, 5.9, 4.1, "a1l"); card(s, 6.85, 1.5, 5.9, 4.1, "a1r");
text(s, "Energy measurement", { x: MX + 0.3, y: 1.65, w: 5.3, h: 0.4, fontSize: 17, bold: true });
bullets(s, [
  "NVML total-energy counter over the timed window; power sampled every 20 ms.",
  "Warm-up before timing; a fresh engine per unit; unit order shuffled; ratios paired within a repeat.",
  "GPU energy only: host CPU and DRAM are not counted (matters for the CPU-side n-gram proposer).",
  "± is the repeat-to-repeat 95% interval of one deterministic workload: measurement noise, not workload variety.",
  "Quality: pass rate on the 101 problems whose reference passes and original fails; paired sign test per problem.",
], { x: MX + 0.3, y: 2.15, w: 5.35, h: 4.4, fontSize: 14 });
text(s, "Pre-registration and errata", { x: 7.15, y: 1.65, w: 5.3, h: 0.4, fontSize: 17, bold: true });
bullets(s, [
  "Predictions derived from Eval 1 data by a script, checksummed and timestamped before the run; first committed after it.",
  "Six predictions (long-context FP8, stacking, boundary layers) added mid-run, when six E3 units existed; Eval 1 data only.",
  "A threshold moved between design and pre-registration: Triton ≥ 2× became ≥ 1.5× (measured 1.83×).",
  "The speculation model uses measured acceptance; the 0.97 'identical outputs' equals batch-1 vs batch-16 noise.",
  "Full list: docs/eval2/ERRATA.md.",
], { x: 7.15, y: 2.15, w: 5.35, h: 4.4, fontSize: 14 });

// A2 full E2 table
s = add("CONTENT", "Appendix");
s.addText("A2 · Code edits (CanItEdit, n = 3): every cell, ratios vs plain decoding", { placeholder: "title" });
const hdr = ["Setting", "J/token b1", "J/token b16", "speed b1", "power b1", "tokens/step", "J per edit b1", "pass b1"];
const rowsE2 = [
  ["plain decoding", "1.00", "1.00", "1.00×", "1.00", "1", "544", "38/101"],
  ["FP8 KV", "0.996", "1.006", "1.00×", "1.00", "1", "544", "31/101"],
  ["draft k=2", "0.603", "0.660", "1.29×", "0.77", "2.94", "328", "38/101"],
  ["draft k=4", "0.590", "0.644", "1.08×", "0.63", "4.80", "321", "38/101"],
  ["n-gram k=4", "0.356", "0.449", "2.41×", "0.86", "3.22", "194", "38/101"],
  ["n-gram k=4 + FP8", "0.371", "0.469", "2.32×", "0.86", "3.06", "202", "31/101"],
  ["n-gram k=8", "0.273", "0.376", "3.24×", "0.88", "4.36", "148", "38/101"],
];
const th = (t) => ({ text: t, options: { bold: true, color: C.accent5, fill: { color: "F0EFEA" } } });
s.addTable([hdr.map(th), ...rowsE2.map((r) => r.map((t, j) => ({ text: t, options: { bold: j === 0 } })))],
  { x: MX, y: 1.55, w: 12.1, colW: [2.4, 1.3, 1.3, 1.25, 1.25, 1.4, 1.7, 1.5], fontSize: 14, fontFace: THEME.bodyFontFace, color: C.text1,
    border: { type: "solid", pt: 0.75, color: "E6E5E1" }, rowH: 0.48, valign: "middle", margin: 0.08 });
text(s, "All J/token 95% intervals are within ±0.02 (largest: draft k=4 at batch 16, ±0.019). Batch-16 pass rates: 38–39 for FP16 cells, 29–30 for FP8, 27–28 for FP8 + n-gram. Clock-locked cells (E4): 38/101.",
  { x: MX, y: 5.6, w: 12.1, h: 0.9, fontSize: 13, color: C.accent5 });

// A3 long context + FP8 quality
s = add("CONTENT", "Appendix");
s.addText("A3 · Long context on FlashInfer, and where FP8's error comes from", { placeholder: "title" });
const rowsE3b = [
  ["vs Eval 1 setup (Triton, FP16, no spec.)", "32k × 4", "16k × 16"],
  ["FP8 KV only", "0.81", "0.74"],
  ["draft k=2", "0.73", "0.78"],
  ["draft k=2 + FP8", "0.63 ± 0.24", "0.64 ± 0.19"],
  ["draft k=2 + FP8 + 1545 MHz", "0.50", "0.51"],
];
s.addTable(rowsE3b.map((r, i) => r.map((t, j) => ({ text: t, options: i === 0 ? { bold: true, color: C.accent5, fill: { color: "F0EFEA" } } : { bold: j === 0 } }))),
  { x: MX, y: 1.55, w: 5.9, colW: [3.3, 1.3, 1.3], fontSize: 14, color: C.text1, border: { type: "solid", pt: 0.75, color: "E6E5E1" }, rowH: 0.5, valign: "middle", margin: 0.08 });
text(s, "n = 2. FP8 against FlashInfer without speculation: predicted 0.783 / 0.698, measured 0.788 / 0.722 (bytes model held).",
  { x: MX, y: 4.25, w: 5.9, h: 0.8, fontSize: 13, color: C.accent5 });
fig(s, "e9_fp8_quality.png", 6.85, 1.5, 5.9, 3.2, "Perplexity increase for FP8 KV with and without FP16 boundary layers");
text(s, "Coder-3B on wikitext-2 and CPython code windows. Keeping layers 0, 1, 34, 35 in FP16 recovers 97% of the 32k excess (predicted ≥ 50%; an even spread would give ~11%). Pass rate and energy of this variant are untested. Not a replication of Eval 1's ×1.24 (different model and text).",
  { x: 6.85, y: 4.75, w: 5.9, h: 1.6, fontSize: 13, color: C.accent5 });

// A4 energy model
s = add("CONTENT", "Appendix");
s.addText("A4 · Deriving the speculation model from Eval 1", { placeholder: "title" });
card(s, MX, 1.5, 12.1, 2.1, "a4calib");
text(s, "Eval 1, chat, batch 1, 0.5B draft with k = 2", { x: MX + 0.3, y: 1.65, w: 11, h: 0.4, fontSize: 16, bold: true });
text(s, "acceptance 0.607 → per-token α 0.71 → 2.21 tokens per step; speed 0.954× → one draft-and-verify step = 2.32 plain steps of time. One 0.5B draft step = 0.66× a 3B step in time (launch-latency bound, not the 0.16× its bytes suggest), at 0.59× the power.",
  { x: MX + 0.3, y: 2.1, w: 11.5, h: 1.3, fontSize: 15 });
[["step cost, draft k = 2", "1 + 2 × 0.66 × 0.59 = 1.77"], ["step cost, draft k = 4", "1 + 4 × 0.66 × 0.59 = 2.55"], ["step cost, n-gram (proposer on the CPU)", "1.07"]].forEach(([a, b], i) => {
  const x = MX + i * 4.1;
  card(s, x, 3.9, 3.85, 1.4, `a4c${i}`);
  text(s, a, { x: x + 0.25, y: 4.02, w: 3.4, h: 0.35, fontSize: 13, color: C.accent5 });
  text(s, b, { x: x + 0.25, y: 4.42, w: 3.4, h: 0.7, fontSize: 18, bold: true, fontFace: THEME.headFontFace });
});
text(s, "J/token ratio = step cost ÷ mean accepted length (measured by vLLM). Draft k = 4 beats k = 2 only when α > 0.85. Step costs implied by Eval 2 edits: 1.77 (draft k=2), 2.83 (draft k=4), 1.15 (n-gram k=4), 1.19 (n-gram k=8): wider verification costs more.",
  { x: MX, y: 5.6, w: 12.1, h: 1.0, fontSize: 14 });

// A5 Eval 1 re-analysis
s = add("CONTENT", "Appendix");
s.addText("A5 · Re-analysis of Eval 1 data: caps vs clocks", { placeholder: "title" });
fig(s, "a2_cap_vs_clock.png", MX, 1.45, 7.6, 5.3, "Eval 1 power cap vs locked clock comparison");
bullets(s, [
  "Power caps down to 300 W leave decode untouched (1.00–1.03): decode draws ~286 W and never reaches the cap. Prefill slows to 0.67×.",
  "A locked clock does act: 1800 MHz gives 0.85× energy at 0.93× speed.",
  "Decode energy per step = fixed cost + 291 pJ per byte moved (R² = 0.990, n = 54).",
  "Upper bound for a decode-only pool provisioned at measured p99 power: 2.0–3.4× tokens per power budget.",
], { x: 8.5, y: 1.55, w: 4.25, h: 5.2, fontSize: 14 });

// A6–A8 literature
const lit = [
  ["Locked 1800 MHz: −20% power, −6.6% speed", "POLCA, Patel et al., ASPLOS 2024 (arXiv:2308.12908)", "“up to 20%” power reclaimed for “maximum up to 7%” loss", "Consistent: inside their range, other GPU"],
  ["Caps leave decode untouched; prefill slows", "Splitwise, Patel et al., ISCA 2024 (arXiv:2311.18677)", "token phase: “almost no latency impact when power capping”", "Consistent; we add energy and the reason"],
  ["Decode memory-bound, prefill compute-bound", "Fernandez et al. 2025 (arXiv:2504.17674)", "prefill compute-bound; decode memory-bound, under-utilises the GPU", "Consistent; we measure it per kernel"],
  ["Draft speculation saves 34–41%; less at batch 16", "same paper", "up to 29% saving at small batch; +26% energy at batch 128", "Consistent direction; our acceptance is higher"],
  ["Speed-up ≠ energy saving", "Dutta et al., EACL Findings 2026 (arXiv:2602.09113)", "saving tracks speed-up “more or less linearly”, slope per model; best 2.5× on HumanEval", "Consistent; we add the cause and a test check"],
  ["Lookup: 2.4–3.2× speed, same outcomes", "Yang et al. 2023, Inference with Reference (arXiv:2304.04487)", "copying from a reference: over 2× speed, identical output", "Consistent; we add energy (0.27–0.36×)"],
  ["Whole-file rewrite is best case for copying", "EfficientEdit, Wang et al. 2025 (arXiv:2506.02780)", "up to 10.4× speed-up on CanItEdit with an edit-aware proposer", "Shows headroom over vLLM's n-gram (3.2×)"],
  ["Triton attention 90% of time under speculation", "PyTorch blog 2025: vLLM V1 on AMD with Triton", "names the ~3-token speculative query case; path chosen by a heuristic", "Consistent with our hypothesis, not proof"],
  ["FlashInfer handles verify without penalty", "FlashInfer, Ye et al., MLSys 2025 (arXiv:2501.01005)", "28–30% lower long-context latency; load-balanced scheduling", "Extends; they don't test verification"],
  ["Default FP8 KV: ×1.24 perplexity at 32k, −7 edits", "KVTuner, Li et al. 2025 (arXiv:2502.04420)", "8-bit KV near lossless in most applications", "Differs: we use uncalibrated scales on a 3B model"],
  ["4 boundary layers carry FP8's error", "same paper", "sensitivity concentrated in a few layers (mid-stack for Llama-3.1-8B)", "Agrees on concentration, not on which layers"],
  ["FP8 energy follows bytes moved", "KIVI, Liu et al., ICML 2024 (arXiv:2402.02750)", "2-bit KV: 2.6× less memory, 2.35–3.47× throughput", "Not comparable: memory, not energy"],
  ["A cap doesn't cut decode energy here", "Samsi et al. 2023, From Words to Watts (arXiv:2310.03003)", "A100, batch 64: 250 → 175 W cap saves 23% energy", "Apparent contradiction: their cap binds, ours doesn't"],
  ["Eval 3 policy idea", "TurboSpec (arXiv:2406.14066); DynamoLLM, HPCA 2025 (arXiv:2408.00741)", "speculation length for goodput; instances and frequency for energy", "Prior art to position against"],
];
const litHdr = ["Our finding", "Published work", "Their claim", "Verdict"].map(th);
[[0, 5, "A6"], [5, 10, "A7"], [10, 14, "A8"]].forEach(([a, b, id], k) => {
  s = add("CONTENT", "Appendix");
  s.addText(`${id} · Comparison with published work (${k + 1} of 3)`, { placeholder: "title" });
  s.addTable([litHdr, ...lit.slice(a, b).map((r) => r.map((t, j) => ({ text: t, options: { bold: j === 3 } })))],
    { x: MX, y: 1.5, w: 12.1, colW: [3.0, 3.2, 3.4, 2.5], fontSize: 12, color: C.text1, border: { type: "solid", pt: 0.75, color: "E6E5E1" }, valign: "middle", margin: 0.08 });
  if (k === 2) text(s, "Rows 1, 2 and 5 were re-checked against the full PDF text on 2026-11-17; each presenter should open the papers they cite. EAGLE/Medusa acceptance figures and ML.ENERGY per-token numbers were not verified and are not used.",
    { x: MX, y: 5.9, w: 12.1, h: 0.7, fontSize: 12, color: C.accent5 });
});

// A9 threats
s = add("CONTENT", "Appendix");
s.addText("A9 · Threats to validity, and how we answer them", { placeholder: "title" });
const threats = [
  ["Best-case workload", "Whole-file rewrites favour lookup. On chat, n-gram acceptance was 3% and it cost energy. Diff-style edits are on the Eval 3 list."],
  ["GPU energy only", "The n-gram proposer runs on the CPU. The GPU saves 396 J per edit; a CPU core at tens of watts for a shorter run can't close that. RAPL is on the Eval 3 list."],
  ["Thin cells", "All E3 and E3b cells are n = 2 and E2b is n = 1; the headline uses 16k × 16, where the intervals are tighter."],
  ["What ± means", "Repeat noise on one deterministic workload. Quality uses a paired sign test over problems, never pooled repeats."],
  ["One GPU, one model, unmodified vLLM", "The models are in bytes and steps, so they make testable predictions for other sizes; untested so far."],
  ["Uncalibrated FP8", "vLLM 0.32 removed on-the-fly scale calculation; calibrated scales are the first FP8 test for Eval 3."],
];
s.addTable(threats.map(([a, b]) => [{ text: a, options: { bold: true } }, { text: b }]),
  { x: MX, y: 1.5, w: 12.1, colW: [3.0, 9.1], fontSize: 14, color: C.text1, border: { type: "solid", pt: 0.75, color: "E6E5E1" }, valign: "middle", margin: 0.1 });

// A10 Eval 3
s = add("CONTENT", "Appendix");
s.addText("A10 · Bridge to Eval 3: two candidate implementations", { placeholder: "title" });
card(s, MX, 1.5, 5.9, 3.6, "optA"); card(s, 6.85, 1.5, 5.9, 3.6, "optB");
text(s, "A · Lever-selection policy", { x: MX + 0.3, y: 1.65, w: 5.3, h: 0.4, fontSize: 17, bold: true, color: C.accent1 });
bullets(s, [
  "Thin layer over unmodified vLLM: picks speculation, KV precision, backend and clock per request type from our two models.",
  "v1: one engine profile per time window (our constants assume the GPU alone).",
  "Oracle beats the best fixed setup by 7–13%, and the best fixed setup flips with the traffic mix; also avoids every measured backfire.",
], { x: MX + 0.3, y: 2.15, w: 5.35, h: 2.9, fontSize: 14 });
text(s, "B · Fix Triton's verify path", { x: 7.15, y: 1.65, w: 5.3, h: 0.4, fontSize: 17, bold: true, color: C.accent2 });
bullets(s, [
  "Kernel work on the 90%-of-GPU-time attention path for short multi-token verify queries.",
  "Gap measured: 1.83× (Triton) vs 0.72× (FlashInfer) at 32k × 4.",
  "Objection to answer first: why not just use FlashInfer? Depends on vLLM's default backend and on upstream changes.",
], { x: 7.15, y: 2.15, w: 5.35, h: 2.9, fontSize: 14 });
text(s, [{ text: "Decision after a 1-day read ", options: { bold: true } }, { text: "of the installed Triton attention code and upstream vLLM. Experiments for completeness: host CPU energy (RAPL), diff-style edits, calibrated FP8 with pass rate, thin cells to n ≥ 3, a FlashInfer baseline profile, a second model size.", options: {} }],
  { x: MX, y: 5.4, w: 12.1, h: 1.2, fontSize: 14 });

(async () => {
  await pres.writeFile({ fileName: OUT });
  const { applyTheme } = require(process.env.PPTX_SKILL + "/scripts/apply_theme.js");
  await applyTheme(OUT, THEME);
  console.log("wrote", path.relative(ROOT, OUT));
})();
