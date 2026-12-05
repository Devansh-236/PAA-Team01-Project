# Eval 3 policy: predictor, rules, choice, correction and simulator, on the real Eval 1 / Eval 2 summaries (no GPU).
import os, sys, unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from policy import measured as M, model as Mo, select as S, sim as Sim

DATA = M.load()
C = Mo.fit(DATA)


class TestModel(unittest.TestCase):
    def test_tau_matches_vllm_mean_accepted_length(self):
        # E2: draft k=2 acceptance 0.970 -> 2.94 tokens/step; ngram k=4 acceptance 0.555 -> 3.22 (vLLM's mean accepted length)
        self.assertAlmostEqual(Mo.tau(2, 0.970), 2.94, places=2)
        self.assertAlmostEqual(Mo.tau(4, 0.555), 3.22, places=2)

    def test_accept_moves_between_k_and_back(self):
        a8 = Mo.accept_at(4, 0.555, 8)
        self.assertLess(a8, 0.555)                       # longer guesses: a smaller share is kept
        self.assertAlmostEqual(Mo.accept_at(8, a8, 4), 0.555, places=4)

    def test_step_cost_reproduces_eval2_constant(self):
        self.assertAlmostEqual(C["C_step"]["draft2"][1], 1.77, places=2)   # Eval 2 calibrated 1.774

    def test_fp8_bytes_model(self):
        self.assertAlmostEqual(Mo.beta_bytes(16, 16000, "fp8"), 0.698, places=2)   # Eval 2 prediction at 16k x 16
        self.assertAlmostEqual(Mo.beta_bytes(1, 560, "fp8"), 1.0, places=2)        # nothing to save on a short edit

    def test_triton_speculation_is_dear_at_long_context(self):
        tri = Mo.decode_ratio(C, ("draft2", "fp16", M.TRITON, None), 16, 16000, 0.824)[0]
        fi = Mo.decode_ratio(C, ("draft2", "fp16", M.FLASHINFER, None), 16, 16000, 0.824)[0]
        self.assertGreater(tri, 1.0)
        self.assertLess(fi, 0.85)

    def test_prefill_dominates_repo_qa_not_edits(self):
        q = Mo.request(C, "repo_qa", S.stock_cfg(), 1)
        e = Mo.request(C, "edit", S.stock_cfg(), 1)
        self.assertGreater(q["prefill_J"] / q["J"], 0.6)
        self.assertLess(e["prefill_J"] / e["J"], 0.05)

    def test_out_of_sample_error_is_bounded(self):
        rows, summ = Sim.validate(C, DATA)
        self.assertLess(summ["out_of_sample"]["median_abs_err"], 0.10)
        self.assertLess(summ["in_sample"]["max_abs_err"], 0.05)


class TestRulesAndChoice(unittest.TestCase):
    def test_rule1_no_speculation_on_triton_at_long_context(self):
        self.assertTrue(S.rules(C, "long", ("draft2", "fp16", M.TRITON, None), 16, 0.8).startswith("rule 1"))
        self.assertIsNone(S.rules(C, "long", ("draft2", "fp16", M.FLASHINFER, None), 16, 0.8))

    def test_rule2_lossless_forbids_fp8_and_eco_needs_large_kv(self):
        self.assertTrue(S.rules(C, "long", ("none", "fp8", M.FLASHINFER, None), 16, 0, "lossless").startswith("rule 2"))
        self.assertIsNone(S.rules(C, "long", ("none", "fp8", M.FLASHINFER, None), 16, 0, "eco"))
        self.assertTrue(S.rules(C, "edit", ("none", "fp8", M.TRITON, None), 1, 0, "eco").startswith("rule 2"))

    def test_rule3_break_even(self):
        self.assertTrue(S.rules(C, "chat", ("ngram4", "fp16", M.TRITON, None), 16, 0.03).startswith("rule 3"))

    def test_choices_follow_the_evidence(self):
        self.assertTrue(S.choose(C, "edit", 1)["cfg"][0].startswith("ngram"))
        self.assertTrue(S.choose(C, "chat", 16)["cfg"][0] in ("draft2", "none"))     # never prompt lookup on chat at batch 16
        lc = S.choose(C, "long", 16)["cfg"]
        self.assertEqual(lc[2], M.FLASHINFER)
        self.assertEqual(S.choose(C, "long", 16)["cfg"][1], "fp16")                  # lossless by default

    def test_latency_target_is_respected_by_prediction(self):
        for t, B in (("edit", 1), ("chat", 1), ("chat", 16), ("long", 16), ("repo_qa", 1)):
            d = S.choose(C, t, B, target=1.0)
            self.assertLessEqual(d["pred_latency_vs_stock"], 1.0 + 1e-9)

    def test_whole_system_mode_prefers_faster_clocks(self):
        g = S.choose(C, "chat", 1, P_host=0.0)["cfg"][3]
        h = S.choose(C, "chat", 1, P_host=300.0)["cfg"][3]
        self.assertEqual((g, h), (1545, 1800))


class TestCorrection(unittest.TestCase):
    def test_low_acceptance_moves_the_choice_off_prompt_lookup(self):
        log = Sim.drift_demo(C, windows=12)
        self.assertTrue(log[0]["choice"].startswith("ngram"))
        self.assertFalse(log[-1]["choice"].startswith("ngram"))
        switched = next(d["window"] for d in log if not d["choice"].startswith("ngram"))
        self.assertLessEqual(switched, 8)

    def test_family_coupling(self):
        tr = S.AcceptanceTracker(C)
        before = tr.get("edit", "ngram4")
        tr.update("edit", "ngram8", 100, 8000)
        self.assertLess(tr.get("edit", "ngram4"), before)


class TestSimulator(unittest.TestCase):
    def test_never_worse_than_stock_and_beats_best_fixed(self):
        for mname, mix in Sim.MIXES.items():
            for B in (1, 16):
                r = Sim.evaluate(C, DATA, mix, B, "lossless", 1.2, 0.0)
                self.assertLess(r["policy"]["ratio"], 1.0, mname)
                self.assertLessEqual(r["policy"]["ratio"], r["best_fixed"]["ratio"] + 1e-9, mname)
                for t, p in r["policy"]["per_type"].items():
                    self.assertLess(p["ratio"], 1.0, f"{mname} {t}: a backfire")

    def test_scoring_uses_measured_cells(self):
        o = Sim.realized(C, DATA, "edit", 1, ("ngram8", "fp16", M.TRITON, None))
        self.assertEqual(o["how"], "measured")
        self.assertAlmostEqual(o["decode_J_ratio"], 0.273, places=3)
        o = Sim.realized(C, DATA, "edit", 1, ("ngram8", "fp16", M.TRITON, 1800))
        self.assertTrue(o["how"].startswith("anchored"))


if __name__ == "__main__":
    unittest.main()
