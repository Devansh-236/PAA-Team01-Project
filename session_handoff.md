# Claude session handoff: PAA Team01 project

> **Paste this into a new Claude Code session** (started in `/Users/devanshvarshney/Downloads/PAA_Project/Prog__AI_Acc/`):
>
> "Read `session_handoff.md`, then `detailed_run_summary.md`, in this folder. Continue as the assistant from the previous session. Follow every constraint in both files. Don't start any GPU job or Colab session without asking me."

Handoff written 2026-10-26, after the previous session finished the G4 run.
- **Previous session transcript:** `~/.claude/projects/-Users-devanshvarshney-Downloads-PAA-Project-Prog--AI-Acc/99e65f4d-5c54-4900-ba0d-4be2eb409c5c.jsonl`. It is very large; grep it rather than reading it whole.
- **Earlier short session:** `4400b659-…jsonl` in the same folder.

---

## 1. Read these in order

1. **This file**: who the user is, how they work, the current state, and open threads.
2. **`detailed_run_summary.md`**: the full record of every run, with configs, results, file paths and constraints. **It holds the data. This file doesn't repeat it.**
3. **Project memory**: `~/.claude/projects/-Users-devanshvarshney-Downloads-PAA-Project-Prog--AI-Acc/memory/MEMORY.md` → `colab-rtxpro6000.md`. It loads automatically.
4. Read these only when relevant:
   - `results/rtxpro6000_g4/summary.md`: the latest and most complete results.
   - `colab_g4/`: the G4 harness code.
   - `~/.claude/skills/colab-operator/SKILL.md`: required for any Colab work.

---

## 2. Who the user is and how they work

- **Who:** Devansh Varshney (devansh.varshney@students.iiit.ac.in), IIIT Hyderabad, course *Programming AI Accelerators*, **Team01**, with Aryan Chaudhary and Paarth Jindal.
- **Project:** power and energy of decode-side LLM optimizations in vLLM:
  - speculative decoding;
  - FP8 KV-cache;
  - earlier, AWQ;
  - power-cap and clock (DVFS) overlay;
  - a POLCA prefill/decode power-asymmetry baseline.
- **Interaction style:**
  - The user often sends just **"check status"**. Answer with a short, factual status: what is running or done, failures, spend, ETA, plus any new results as a compact table.
  - They type `/context` now and then; nothing to do for that.
  - They want **results first**: don't trade quality to fit time slots. They also care about cost (Colab CU) and want spend reported.
  - They hold you to the plan. When the POLCA baseline was briefly left out of the G4 plan, they asked "where is achieving the baseline part with polca assymetry here?", so keep the baseline central.
  - When they ask a question about options ("headroom will be better with which options?"), give a clear recommendation and proceed.
  - They want honest reporting of bugs and caveats. In the previous session a prefix-cache measurement bug was found, disclosed, fixed and re-run, and that was well received.
- **Hard constraints** (details in `detailed_run_summary.md` §1):
  - **turing: keep idle.** Read-only checks only.
  - Don't hog GPUs.
  - Keep remote files inside the team folders.
  - Reset the RTX power cap and clocks at the end of each slot.
  - Never write credentials to files. They were shared in chat earlier and were deliberately **not** recorded. Ask the user if they're needed, and pass them only through `SSH_ASKPASS` or stdin.
  - **Colab:** follow the colab-operator skill exactly:
    - `-s <name>` and `--timeout` on every command;
    - background `exec`;
    - checksum-verify downloads before `colab stop`;
    - confirm with `colab sessions` and `colab usage`;
    - never end a turn with a session you created still running unannounced.
  - Ask before provisioning a GPU type or rate the user hasn't approved.

---

## 3. What the previous session did (chronological, brief)

| When (2026) | Work |
|---|---|
| Sep 20 | Reformatted the proposal into a 3-page `main.tex` (now outdated). |
| Oct 2–9 | Built the slide deck artifact https://claude.ai/artifact/YGderoSzf6H6Hjrdqi2UuN (now outdated) and the Week-1 T4 feasibility notebook. |
| Oct 14–16 | Built the baseline and grid notebooks. Ran them on **turing L40S** (slurm) and the **RTX PRO 5000** (booking-gated, sudo), including the cap/clock sweep and overlay. Wrote `sync_results.sh`. Fixed several bugs: ncu clock lock, Python.h, the backend regex, and slot or VPN interruptions. |
| Oct 16 | The user asked that turing be kept idle. It has been idle since. |
| Oct 23 | A100 FP8-KV check: the Colab run failed because `ninja` was missing. Fixed in code, **never re-run**, now deprioritized. |
| Oct 23–25 | Planned and built the fresh **Colab G4 (RTX PRO 6000, 600 W)** study (`colab_g4/`). Dry-ran it locally with a fake vLLM. |
| Oct 25 14:44–21:57 UTC | Ran G4 stages 0→4: all units ok. Fixed the stage-3 cached-prefill bug and re-ran the 10 affected units. Synced, checksum-verified 452/452 files, ran `colab stop`. About 64 CU. |
| Oct 26 | Wrote `detailed_run_summary.md` (full run record) and this file. Copied the G4 operation scripts into `colab_g4/ops/` and updated the memory note. |

---

## 4. Current state (verified at handoff)

- **Nothing is running anywhere.**
  - Colab: no sessions, usage 0.00/hr, **balance 136.23 CU**.
  - turing: idle from our side.
  - RTX: not logged in.
- **All results are local** under `results/`:
  - `l40s_turing/`
  - `rtxpro5000/`
  - `rtxpro6000_g4/`, the latest
- No background tasks or watchers are left over. Scratchpad files from the old session may be gone; everything needed was copied into the project.

---

## 5. Open threads / likely next requests

These are offered, not yet requested. Wait for the user to choose.

1. **A results page or slides for the team.** The previous session offered "a results page or slides for the team".
   - The old deck is out of date.
   - Note: for an artifact, the Artifact tool and its quickstart flow apply.
   - G4 figures don't exist yet; plot them from `results/rtxpro6000_g4/summary.json`.
2. **Update `main.tex` / the report** with the findings in `detailed_run_summary.md` §8.
3. **Analyse the Nsight Compute counters** (`profiles/` of the L40S and RTX baselines). This is still an unmet proposal criterion.
4. **Optional follow-up experiments.** These need the user's approval plus Colab CU.
   - The spec-decode slowdown at long context on TRITON_ATTN: try FLASHINFER.
   - FP8 KV with calibrated scales, because perplexity is up to ×1.24 worse at 32k.
   - Use the G4 rerun recipe in `detailed_run_summary.md` §9. The full chain took ~7 h and ~64 CU; a targeted rerun would cost much less.
5. **The A100 FP8 check:** only if the user asks. Never on turing unless they say so.

---

## 6. Practical notes for tools

- **Colab CLI 0.7.5 is already authenticated** on this Mac. The ssh key is `~/.ssh/colab_ed25519`.
  - For rsync or ssh to a session, build a config from `colab_g4/ops/colab_session.sshcfg.template` (replace `<SESSION>`), and only for a session listed in `colab sessions`.
- **Re-analysis:** `python3 colab_g4/analyze.py results/rtxpro6000_g4` regenerates `summary.md`/`summary.json`. It uses stdlib only and runs locally.
- **Earlier grids:** each run folder has its own `summary.md`/`opt_summary.md` and `STATUS.md`. The executed notebooks are in `results/<gpu>/`.
- **Bash timeout:** tool calls time out after 10 min. Use background runs for anything longer.
- **Scratchpad:** use the session's scratchpad for temp files. Project files stay in the project folder.
