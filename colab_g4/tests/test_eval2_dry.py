import glob, json, os, subprocess, sys, tempfile, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
ALL = "5p,5a,5b,5d,5e,5f,5g,5t,5c"   # profiling last: an ncu clock lock or hang cannot touch a measurement stage
FAKE_BIN = os.path.join(HERE, "fake_bin")


def seed_workload(out):
    wl = f"{out}/workload"
    os.makedirs(wl, exist_ok=True)
    probs = [{"id": i, "name": f"p{i}", "before": f"def f():\n    return {i}", "after": f"def f():\n    return {i + 1}",
              "tests": f"assert f() == {i + 1}", "instruction": "increment"} for i in range(4)]
    json.dump(probs, open(f"{wl}/edit_problems.json", "w"))
    mk = lambda p, ctx="": {"id": p["id"], "prompt": f"{ctx}Instruction: increment\n\n```python\n{p['after']}\n```"}
    json.dump([mk(p) for p in probs], open(f"{wl}/edit_prompts.json", "w"))
    json.dump([mk(p, "CTX " * 50) for p in probs], open(f"{wl}/edit_long_prompts.json", "w"))
    json.dump(list(range(1000, 41000)), open(f"{wl}/code_long_ids.json", "w"))
    open(f"{wl}/wikitext2.txt", "w").write("the quick brown fox " * 600)


def dry(stages=ALL, tools=True, **env_extra):
    """Full chain against fake vLLM / NVML; tools=True also puts fake nvidia-smi, ncu and nsys on PATH."""
    out = tempfile.mkdtemp(prefix="e2dry_")
    seed_workload(out)
    path = os.environ.get("PATH", "")
    if tools:
        path = FAKE_BIN + os.pathsep + path
    else:   # hide any real CUDA tools too
        path = os.pathsep.join(p for p in path.split(os.pathsep) if "cuda" not in p and "nsight" not in p)
    env = dict(os.environ, PAA_OUT=out, PAA_VPY=sys.executable, PYTHONPATH=os.path.join(CODE, "fake_vllm"), PATH=path,
               PAA_TIME_SCALE="0.002", PAA_SKIP_WORKLOAD="1", PAA_CACHE=os.path.join(out, "cache"),
               FAKE_GPU_STATE=os.path.join(out, "gpu_state"), FAKE_TOOL_LOG=os.path.join(out, "tool_log.jsonl"), **env_extra)
    p = subprocess.run([sys.executable, os.path.join(CODE, "eval2.py"), "--stages", stages], env=env, capture_output=True,
                       text=True, timeout=900)
    return out, p


def units(out, st):
    return {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(f"{out}/s{st}/raw/*.json")}


class Eval2DryRun(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out, cls.p = dry()

    def test_every_stage_marker_is_done(self):
        for st in ALL.split(","):
            self.assertTrue(os.path.exists(f"{self.out}/markers/{st}.DONE"), f"{st}: {self.p.stdout[-1500:]}")

    def test_unit_counts_and_all_ok(self):
        want = {"5a": 6, "5b": 12, "5d": 21, "5e": 3, "5f": 18, "5g": 4}
        for st, n in want.items():
            u = units(self.out, st)
            self.assertEqual(len(u), n, st)
            bad = [k for k, r in u.items() if not r.get("ok")]
            self.assertEqual(bad, [], f"{st}: {[(k, u[k].get('error')) for k in bad][:2]}")

    def test_profiling_units_decode_first_one_range_each(self):
        u = units(self.out, "5c")
        self.assertEqual(sorted(u), sorted(["ncu_decode_b1_none", "ncu_decode_b16_none", "ncu_decode_b1_draft2", "ncu_prefill_2k_none",
                                            "nsys_none_TRITON_ATTN", "nsys_draft2_TRITON_ATTN", "nsys_draft2_FLASHINFER"]))
        for k, r in u.items():
            if k.startswith("ncu_"):
                self.assertLessEqual(json.load(open(f"{self.out}/s5c/cfg/{k}.json"))["gpu_mem"], 0.15, k)

    def test_every_ncu_call_disables_clock_control(self):
        calls = [json.loads(l) for l in open(f"{self.out}/tool_log.jsonl")]
        ncu = [c for c in calls if c["tool"] == "ncu" and "--import" not in c["argv"] and "--version" not in c["argv"]]
        self.assertGreaterEqual(len(ncu), 5)   # preflight check + 4 units
        for c in ncu:
            self.assertIn("--clock-control", c["argv"])
            self.assertEqual(c["argv"][c["argv"].index("--clock-control") + 1], "none")
        units_ = [c for c in ncu if "--nvtx-include" in c["argv"]]
        self.assertEqual([c["argv"].count("--nvtx-include") for c in units_], [1] * len(units_))

    def test_nsys_runs_in_process_and_stats_filter_the_decode_range(self):
        calls = [json.loads(l) for l in open(f"{self.out}/tool_log.jsonl")]
        prof = [c for c in calls if c["tool"] == "nsys" and c["argv"][0] == "profile" and "s5c" in " ".join(c["argv"])]
        self.assertEqual(len(prof), 3)
        self.assertTrue(all(c["mp"] == "0" for c in prof))
        stats = [c for c in calls if c["tool"] == "nsys" and c["argv"][0] == "stats" and "s5c" in " ".join(c["argv"])]
        self.assertTrue(stats and all("--filter-nvtx" in c["argv"] for c in stats))
        r = units(self.out, "5c")["nsys_draft2_TRITON_ATTN"]
        self.assertTrue(r["kernels_captured"])

    def test_preflight_records_working_profilers_and_clock_check(self):
        ch = json.load(open(f"{self.out}/s5p/choice.json"))
        self.assertTrue(ch["ncu_ok"])
        self.assertTrue(ch["nsys_ok"])
        self.assertIn("clock_after_ncu", units(self.out, "5c")["ncu_decode_b1_none"])

    def test_clock_units_record_restore(self):
        for k, r in units(self.out, "5f").items():
            self.assertIn("restored", r, k)
            self.assertEqual(r["applied"]["setting"][0], "clk", k)

    def test_edit_units_have_energy_and_outputs(self):
        r = units(self.out, "5d")["r1_ngram4_fp16kv"]
        e = next(p for p in r["phases"] if p["name"] == "edit_b1")
        self.assertGreater(e["J_per_token"], 0)
        self.assertEqual(len(e["outputs"]), 4)
        self.assertEqual(r["cfg_model"], "Qwen/Qwen2.5-Coder-3B-Instruct")

    def test_passrate_written(self):
        pr = json.load(open(f"{self.out}/s5t/passrate.json"))
        self.assertEqual(len(pr["runnable_ids"]), 4)
        self.assertEqual(pr["units"]["s5d/r1_none_fp16kv/edit_b1"]["pass"], 4)


class Eval2AddOnStages(unittest.TestCase):
    """E3b (best long-context stack on FlashInfer) and E5-lite (FP8 KV with boundary layers kept in FP16), run after the chain."""
    @classmethod
    def setUpClass(cls):
        cls.out, cls.p = dry("5p,5b,5h,5i")

    def test_e3b_units(self):
        u = units(self.out, "5h")
        want = {f"r{r}_{c}" for r in (1, 2) for c in ("none_fp16kv", "none_fp8kv", "draft2_fp16kv", "draft2_fp8kv", "draft2_fp8kv_clk1545")}
        self.assertEqual(set(u), want, self.p.stdout[-1500:])
        self.assertTrue(all(r["ok"] for r in u.values()))
        self.assertTrue(all(json.load(open(f"{self.out}/s5h/cfg/{k}.json"))["attention_backend"] == "FLASHINFER" for k in u))
        self.assertEqual(u["r1_draft2_fp8kv_clk1545"]["applied"]["setting"], ["clk", 1545])

    def test_e3b_uses_the_same_context_windows_as_e3(self):
        a = json.load(open(f"{self.out}/s5h/cfg/r1_none_fp16kv.json"))["phases"]
        b = json.load(open(f"{self.out}/s5b/cfg/r1_none_TRITON_ATTN.json"))["phases"]
        seeds = lambda ph: sorted((p["name"], p.get("seed")) for p in ph if p["kind"] == "ctx")
        self.assertEqual(seeds(a), seeds(b))

    def test_e5_lite_units(self):
        u = units(self.out, "5i")
        self.assertEqual(set(u), {"ppl_fp16kv", "ppl_fp8kv", "ppl_fp8skip"})
        eng = json.load(open(f"{self.out}/s5i/cfg/ppl_fp8skip.json"))["engine"]
        self.assertEqual(eng["kv_cache_dtype"], "fp8")
        self.assertEqual(eng["kv_cache_dtype_skip_layers"], ["0", "1", "34", "35"])


class Eval2DryRunFailures(unittest.TestCase):
    def test_profiling_skipped_without_tools(self):
        out, p = dry("5p,5c", tools=False)
        ch = json.load(open(f"{out}/s5p/choice.json"))
        if ch["ncu"] and not ch["ncu"].startswith(FAKE_BIN):
            # the test hides CUDA folders from PATH, but a distro-installed Nsight (e.g. /usr/bin/ncu) cannot be hidden
            self.skipTest(f"a real ncu is installed at {ch['ncu']}; this test needs a machine without Nsight Compute")
        self.assertIsNone(ch["ncu"])
        self.assertEqual(units(out, "5c"), {})
        self.assertTrue(os.path.exists(f"{out}/markers/5c.DONE"), p.stdout[-1500:])

    def test_ncu_that_profiles_nothing_is_not_ok(self):
        out, p = dry("5p", FAKE_NCU_MODE="noprof")
        self.assertFalse(json.load(open(f"{out}/s5p/choice.json"))["ncu_ok"])

    def test_empty_nsys_capture_is_flagged(self):
        out, p = dry("5p,5c", FAKE_NSYS_EMPTY="1")
        ch = json.load(open(f"{out}/s5p/choice.json"))
        self.assertFalse(ch["nsys_ok"])   # the smoke test caught it: no nsys units are spent
        self.assertEqual([k for k in units(out, "5c") if k.startswith("nsys")], [])

    def test_hung_cell_is_not_retried_in_later_repeats(self):
        out, p = dry("5p,5d", FAKE_VLLM_HANG='"num_speculative_tokens": 8', PAA_TIMEOUT_SCALE="0.003")
        u = units(out, "5d")
        self.assertIn("r1_ngram8_fp16kv", u)
        self.assertEqual(u["r1_ngram8_fp16kv"]["rc"], -9)
        self.assertNotIn("r2_ngram8_fp16kv", u)
        self.assertNotIn("r3_ngram8_fp16kv", u)
        self.assertIn("r3_ngram4_fp16kv", u)

    def test_kv_scales_ignored_warning_disables_e5(self):
        out, p = dry("5p", FAKE_VLLM_CALC_SCALES_IGNORED="1")
        self.assertFalse(json.load(open(f"{out}/s5p/choice.json"))["kv_scales_ok"])

    def test_scale_units_send_real_code_as_first_request(self):
        out, p = dry("5p,5g")
        for k, r in units(out, "5g").items():
            self.assertGreaterEqual(r.get("calib_first_tokens", 0), 4096, k)

    def test_draft_engine_failure_is_recorded_and_chain_continues(self):
        out, p = dry("5p,5d", FAKE_VLLM_FAIL="Coder-0.5B")
        self.assertTrue(os.path.exists(f"{out}/markers/5d.DONE"), p.stdout[-1500:])
        u = units(out, "5d")
        self.assertFalse(u["r1_draft2_fp16kv"]["ok"])
        self.assertTrue(u["r1_draft2_fp16kv"].get("error_lines") or u["r1_draft2_fp16kv"].get("error"))
        self.assertTrue(u["r1_ngram4_fp16kv"]["ok"])

    def test_flashinfer_failure_routes_e2b_to_triton(self):
        out, p = dry("5p,5b,5e", FAKE_VLLM_FAIL="FLASHINFER")
        ch = json.load(open(f"{out}/s5p/choice.json"))
        self.assertFalse(ch["flashinfer_spec_ok"])
        self.assertEqual(ch["e2b_backend"], "TRITON_ATTN")
        self.assertTrue(os.path.exists(f"{out}/markers/5e.DONE"), p.stdout[-1500:])

    def test_kv_scales_rejected_skips_e5(self):
        out, p = dry("5p,5g", FAKE_VLLM_CALC_SCALES_REJECT="1")
        ch = json.load(open(f"{out}/s5p/choice.json"))
        self.assertFalse(ch["kv_scales_ok"])
        self.assertEqual(units(out, "5g"), {})
        self.assertTrue(os.path.exists(f"{out}/markers/5g.DONE"))


if __name__ == "__main__":
    unittest.main()
