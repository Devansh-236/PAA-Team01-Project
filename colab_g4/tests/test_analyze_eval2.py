import json, os, subprocess, sys, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from test_eval2_dry import dry  # noqa: E402


class AnalyzeEval2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out, _ = dry("5p,5a,5b,5d,5e,5f,5g,5t,5c,5h,5i")
        pred = [{"id": "E2-ngram-J", "experiment": "E2", "metric": "e2.ngram4_fp16kv.edit_b1.J_ratio.mean", "op": "<=", "value": 0.6},
                {"id": "E1-anchor", "experiment": "E1", "metric": "e1.coder_vs_qwen.decode_b1_J.mean", "op": "within", "value": 1.0, "tol": 0.03},
                {"id": "missing", "experiment": "E9", "metric": "e9.nothing", "op": "<=", "value": 1}]
        cls.pred_path = os.path.join(cls.out, "predictions.json")
        json.dump(pred, open(cls.pred_path, "w"))
        json.dump({"e_step": {"ngram4": 1.07, "draft2": 1.77}, "long_ctx_clock_factor_1545": 0.83},
                  open(os.path.join(cls.out, "spec_energy_model.json"), "w"))
        p = subprocess.run([sys.executable, os.path.join(CODE, "analyze_eval2.py"), cls.out, cls.pred_path], capture_output=True, text=True)
        assert p.returncode == 0, p.stderr[-2000:]
        cls.S = json.load(open(os.path.join(cls.out, "summary_eval2.json")))

    def test_sections_present(self):
        for k in ("e1", "e2", "e2b", "e3", "e4", "e5", "prof", "predictions"):
            self.assertIn(k, self.S)

    def test_e2_ratios_are_paired_over_three_repeats(self):
        self.assertEqual(self.S["e2"]["ngram4_fp16kv"]["edit_b1"]["J_ratio"]["n"], 3)
        self.assertAlmostEqual(self.S["e2"]["none_fp16kv"]["edit_b1"]["J_ratio"]["mean"], 1.0)
        self.assertEqual(self.S["e2"]["none_fp16kv"]["edit_b1"]["pass_rate"]["mean"], 1.0)

    def test_e2_speculation_rows_carry_the_energy_model(self):
        row = self.S["e2"]["ngram4_fp16kv"]["edit_b1"]
        self.assertAlmostEqual(row["model_J"], 1.07 / row["mean_accepted_len"]["mean"], places=6)
        self.assertNotIn("model_J", self.S["e2"]["none_fp16kv"]["edit_b1"])

    def test_e2b_reports_prefix_cache_hits(self):
        self.assertGreater(self.S["e2b"]["cells"]["none"]["prefix_hit"], 0.5)

    def test_e4_counts_only_units_whose_clock_was_applied(self):
        row = self.S["e4"]["ngram4"]["clk1545"]
        self.assertEqual(row["units_clock_ok"], 3)
        self.assertAlmostEqual(row["sm_MHz"]["mean"], 1545, delta=1)

    def test_e3_checks_recorded_backend(self):
        self.assertEqual(self.S["e3"]["FLASHINFER"]["draft2"]["ctx_b4_32k"]["backend_mismatch_units"], 0)

    def test_e2_rows_carry_sm_clock_and_model_only_at_batch1(self):
        self.assertIn("sm_MHz", self.S["e2"]["none_fp16kv"]["edit_b1"])
        self.assertNotIn("model_J", self.S["e2"]["ngram4_fp16kv"]["edit_b16"])

    def test_e5_flags_scales_that_changed_nothing(self):
        self.assertTrue(self.S["e5"]["fp8calc_identical_to_fp8kv"])

    def test_ncu_profiles_parsed(self):
        self.assertIn("gemm", self.S["prof"]["ncu"]["decode_b1_none"]["decode_b1"])

    def test_nsys_profiles_parsed_with_nvtx_suffix(self):
        self.assertEqual(sorted(self.S["prof"]["nsys"]), ["draft2_FLASHINFER", "draft2_TRITON_ATTN", "none_TRITON_ATTN"])
        self.assertIn("attention", self.S["prof"]["nsys"]["draft2_TRITON_ATTN"]["by_class_pct"])

    def test_xqa_kernel_mha_counts_as_attention(self):
        self.assertAlmostEqual(self.S["prof"]["nsys"]["draft2_FLASHINFER"]["by_class_pct"]["attention"], 70.0, places=3)

    def test_e3b_rows_have_stacking_prediction_and_stock_reference(self):
        row = self.S["e3b"]["draft2_fp8kv"]["ctx_b4_32k"]
        for k in ("J_ratio", "J_vs_stock", "speed_vs_stock", "predicted", "stack_error"):
            self.assertIn(k, row)
        self.assertEqual(row["J_ratio"]["n"], 2)
        clk = self.S["e3b"]["draft2_fp8kv_clk1545"]["ctx_b16_16k"]
        self.assertAlmostEqual(clk["predicted"], self.S["e3b"]["draft2_fp8kv"]["ctx_b16_16k"]["J_ratio"]["mean"] * 0.83, places=6)

    def test_e5_lite_reports_recovered_share(self):
        self.assertIn("fp8skip", self.S["e5"])
        self.assertIn("skip_recovered", self.S["e5"])

    def test_e4_has_prediction_next_to_measurement(self):
        row = self.S["e4"]["ngram4"]["clk1545"]
        self.assertIn("predicted", row)
        self.assertIn("J_ratio_vs_600", row)

    def test_prediction_verdicts(self):
        v = {p["id"]: p["verdict"] for p in self.S["predictions"]}
        self.assertIn(v["E2-ngram-J"], ("held", "missed"))
        self.assertEqual(v["missing"], "no data")

    def test_markdown_written(self):
        md = open(os.path.join(self.out, "summary_eval2.md")).read()
        self.assertIn("E2", md)
        self.assertIn("Predictions", md)


if __name__ == "__main__":
    unittest.main()
