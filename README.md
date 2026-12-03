# Joules per Code Edit

**Team01 · Programming AI Accelerators**
Devansh Varshney (2023102042) · Aryan Chaudhary (2023114015) · Paarth Jindal (2023101050)

We measure how much **GPU energy** a language model spends to generate text, and which serving settings ("levers") reduce it without breaking the output. The levers are:
- power caps;
- locked SM clocks;
- an FP8 KV cache;
- speculative decoding with a draft model or prompt lookup;
- the choice of attention kernel.

Everything runs in vLLM (unmodified) on NVIDIA GPUs. The main results come from an RTX PRO 6000 Blackwell (600 W) on Colab.

- **Eval 1** characterised the levers on chat prompts across four GPUs, using the POLCA prefill/decode power asymmetry as the baseline.
- **Eval 2** moved to **code edits with tests** on Qwen2.5-Coder-3B, explained every result with two simple models written down before the run, and found where the long-context penalty comes from.
- **Eval 3** builds a policy that picks the lever combination per request type.

For the full state of the project, how to run things and what is open, read **[PROJECT_HANDOFF.md](PROJECT_HANDOFF.md)**.

---

## Headline results (Eval 2, RTX PRO 6000, Qwen2.5-Coder-3B)

| Finding | Number | Evidence |
|---|---|---|
| Prompt lookup cuts the GPU energy of a code edit to about a quarter | 544 J → **148 J** per edit (k = 8), 3.2× faster | `results/rtxpro6000_g4_eval2/s5d/` |
| Speculation does not change answers; FP8 KV does | 38/101 edits pass with every lossless setting; FP8: 31/101 (9 lost, 2 gained) | `s5t/passrate.json` |
| Energy follows step cost ÷ tokens per step | Model 0.60 vs measured 0.60 (draft k = 2); 7–11% above the model for wider verification | `summary_eval2.md` (E2) |
| Eval 1's long-context speculation penalty was the attention kernel | Draft model at 16k × 16: Triton 1.15×, FlashInfer 0.75×; both kernels equal without speculation | `s5b/` |
| The profiler locates it | Attention = 90.5% of GPU time with a draft model on Triton; 34.5% on FlashInfer | `s5c/profiles/` |
| FP8 KV follows bytes moved: no saving on short edits, 21–28% at long context | Predicted 0.783 / 0.698, measured 0.788 / 0.722 | `s5h/` |
| Levers combine | Prompt lookup + 1800 MHz clock: 0.30× at 2.2× speed (code edits). Draft + FP8 + 1545 MHz: 0.50× (long context) | `s5f/`, `s5h/` |
| FP8's quality loss sits in a few layers | Perplexity ×1.24 at 32k; keeping 4 of 36 layers in 16-bit: ×1.007 | `s5i/` |

All ratios are against plain decoding (no speculation, 16-bit KV, default clock) on the same workload and in the same repeat. Caveats (number of repeats, best-case workload, GPU-only energy, self-attested pre-registration) are listed in [docs/eval2/ERRATA.md](docs/eval2/ERRATA.md) and in appendix A1 of the slides.

## Eval 1 in brief (chat prompts, Qwen2.5-3B)

| Finding | Number |
|---|---|
| POLCA asymmetry (prefill power ÷ decode power) is set by the power cap | T4 0.96, RTX PRO 5000 1.00, L40S 1.22, RTX PRO 6000 at 300 W 1.05, at 600 W **2.10** |
| Power caps never reach decode; a locked clock does | Decode draws about 286 of 600 W; 1545–1800 MHz gives 0.84× (RTX PRO 6000) and 0.77× (RTX PRO 5000) |
| FP8 KV pays only when the KV cache is large | 1.00× at 2k × 1, 0.63× at 32k × 32; perplexity ×1.07–1.24 |
| Draft speculation is the best software lever at batch 1 | 0.69–0.80×; neutral or worse at batch 16 and at long context |

Full Eval 1 tables: `results/rtxpro6000_g4/summary.md` (and the L40S and RTX PRO 5000 folders).

---

## Repository map

| Path | What it is |
|---|---|
| `slides/eval2/` | **Eval 2 talk** (Beamer): `Team01_Evaluation2.pdf`, the speaker-notes build, `Team01_Evaluation2_speaker_notes.md`, and a PowerPoint/Google Slides version with presenter-only notes (`Team01_Evaluation2_with_notes.pptx`) |
| `Team01_Evaluation1.pdf`, `Team01_Evaluation1_speaker_notes.md` | Eval 1 talk and notes |
| `colab_g4/` | Measurement harness for the RTX PRO 6000 (Colab G4). Eval 1: `run.py`, `workload.py`, `analyze.py`. Eval 2: `eval2.py`, `workload_code.py`, `passrate.py`, `analyze_eval2.py`. Shared: `common.py`, `probe.py`, `setup*.sh` |
| `colab_g4/tests/`, `colab_g4/fake_vllm/` | 55 unit tests that run the whole pipeline on a fake vLLM and fake GPU tools |
| `colab_g4/ops/` | Drivers and watchers used to launch runs on the Colab VM |
| `analysis/` | Eval 1 re-analyses (`a1`–`a7`), the prediction generator (`derive_predictions.py`) and figure scripts (`beamer_figs.py`, `e_figs.py`, `deck_figs.py`) |
| `docs/eval2/` | Pre-registered predictions (`predictions.md`, `.json`, `PREREGISTERED.txt`), `ERRATA.md`, the experiment design (`design.md`), the literature comparison and Q&A (`literature_and_qa.md`), `baselines.md`, model constants and analysis outputs (`*.json`) |
| `docs/eval1/run_records.md` | Detailed records of every Eval 1 run (T4, L40S, RTX PRO 5000, A100, RTX PRO 6000), cross-GPU findings, AWQ results |
| `figures/eval2/` | All Eval 2 figures (`beamer/` = the talk's figures) |
| `results/rtxpro6000_g4_eval2/` | **Eval 2 raw data** (see below) |
| `results/rtxpro6000_g4/` | Eval 1 study on the RTX PRO 6000 |
| `results/l40s_turing/`, `results/rtxpro5000/` | Eval 1 runs on the L40S (turing cluster) and RTX PRO 5000 |
| `team01_PAA/`, `*.ipynb`, `sync_results.sh` | Eval 1 notebooks and cluster job scripts (L40S, RTX PRO 5000, Colab T4 feasibility) |
| `main.tex`, `refs.bib`, `T-10_Project_Proposal.pdf`, `old_proposal.*` | Project proposal |

### Eval 2 data: `results/rtxpro6000_g4_eval2/`

| Folder | Experiment |
|---|---|
| `s5p/` | Preflight: backend, profiler and option checks |
| `s5a/` | **E1** model swap: Coder-3B vs Qwen2.5-3B |
| `s5b/` | **E3** long context: Triton vs FlashInfer, with and without speculation |
| `s5d/` | **E2** code edits (CanItEdit, 105 tasks): speculation methods, draft length, FP8, batch 1 and 16 |
| `s5e/` | **E2b** code edits with a shared 16k repository context |
| `s5f/` | **E4** speculation combined with locked clocks (1800, 1545 MHz) |
| `s5t/` | Test pass rate of every generated edit (`passrate.json`) |
| `s5c/` | Nsight Compute and Nsight Systems profiling (`profiles/*.csv`) |
| `s5h/` | **E3b** long-context lever combinations on FlashInfer |
| `s5i/` | **E5-lite** FP8 perplexity with 16-bit boundary layers |

Each stage folder holds `raw/` (per-unit results), `traces/` (20 ms power traces), `logs/` (engine logs) and `cfg/` (exact configuration). The top level has `summary_eval2.md` / `.json` (every table and every prediction verdict), `run.log` (timeline), `env/` (software versions) and `vm_sha256_final.txt` (checksums verified against the VM). Nsight Compute `.ncu-rep` files and Nsight Systems `.sqlite` files are not in git because of their size.

---

## Reproduce

```bash
# unit tests (no GPU needed; about 3 minutes)
cd colab_g4 && python3 -W ignore -m unittest discover tests && cd ..

# all Eval 2 tables and prediction verdicts from the raw data
python3 colab_g4/analyze_eval2.py results/rtxpro6000_g4_eval2 docs/eval2/predictions.json

# figures
python3 analysis/beamer_figs.py && python3 analysis/e_figs.py && DECK=1 python3 analysis/e_figs.py && python3 analysis/deck_figs.py

# slides (needs tectonic) and the PowerPoint version with notes
cd slides/eval2 && tectonic Team01_Evaluation2.tex && tectonic Team01_Evaluation2_notes.tex && cd ../..
uv run --with python-pptx --with pypdf python slides/eval2/make_pptx.py
```

Running new GPU experiments is described in [PROJECT_HANDOFF.md](PROJECT_HANDOFF.md#8-rerun-recipes).
