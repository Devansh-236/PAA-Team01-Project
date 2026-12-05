# Eval 3 GPU stage end to end against the fake vLLM / NVML: preflight, every plan unit x 3 repeats, the pass-rate scorer.
import glob, json, os, shutil, subprocess, sys, tempfile, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from test_eval2_dry import seed_workload, FAKE_BIN, units   # noqa: E402

PLAN = json.load(open(os.path.join(CODE, "eval3_plan.json")))


def dry(stages="6p,6h,6t", **env_extra):
    out = tempfile.mkdtemp(prefix="e3dry_")
    seed_workload(out)
    shutil.copy(os.path.join(CODE, "serve_prompts.json"), f"{out}/workload/serve_prompts.json")
    ep = json.load(open(f"{out}/workload/edit_prompts.json"))   # the real set has 105 prompts; windows step through it
    json.dump([ep[i % len(ep)] for i in range(105)], open(f"{out}/workload/edit_prompts.json", "w"))
    env = dict(os.environ, PAA_OUT=out, PAA_VPY=sys.executable, PYTHONPATH=os.path.join(CODE, "fake_vllm"),
               PATH=FAKE_BIN + os.pathsep + os.environ.get("PATH", ""), PAA_TIME_SCALE="0.002", PAA_SKIP_WORKLOAD="1",
               PAA_CACHE=os.path.join(out, "cache"), FAKE_GPU_STATE=os.path.join(out, "gpu_state"),
               FAKE_TOOL_LOG=os.path.join(out, "tool_log.jsonl"), **env_extra)
    p = subprocess.run([sys.executable, os.path.join(CODE, "eval3.py"), "--stages", stages], env=env, capture_output=True,
                       text=True, timeout=1200)
    return out, p


class Eval3DryRun(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out, cls.p = dry()
        cls.u = units(cls.out, "6h")

    def test_markers_done(self):
        for st in ("6p", "6h", "6t"):
            self.assertTrue(os.path.exists(f"{self.out}/markers/{st}.DONE"), f"{st}: {self.p.stdout[-2000:]}")

    def test_every_plan_unit_three_repeats_ok(self):
        self.assertEqual(len(self.u), 3 * len(PLAN["units"]))
        bad = [(k, r.get("error")) for k, r in self.u.items() if not r.get("ok")]
        self.assertEqual(bad, [])

    def test_phases_match_the_plan(self):
        for cs, tb in PLAN["units"].items():
            r = self.u["r1_" + cs.replace("/", "_")]
            names = {ph["name"] for ph in r["phases"]}
            for t, B in tb:
                self.assertIn(f"{t}_b{B}", names, cs)
                if t == "repo_qa":
                    self.assertIn(f"repo_qa_b{B}_prefill", names)
                    self.assertIn(f"repo_qa_b{B}_fill", names)

    def test_clock_locked_only_when_the_plan_says(self):
        for k, r in self.u.items():
            clk = k.rsplit("_", 1)[1]
            applied = (r.get("applied") or {}).get("setting")
            if clk == "default":
                self.assertFalse(applied, k)
            else:
                self.assertEqual(list(applied), ["clk", int(clk)], k)

    def test_edit_and_chat_phases_reset_the_prefix_cache(self):
        r = self.u["r1_" + "none_fp16_Triton_default"]
        for ph in r["phases"]:
            if ph["name"].startswith(("edit_", "chat_")):
                self.assertIs(ph.get("prefix_reset"), True, ph["name"])

    def test_clock_switch_timing_recorded(self):
        with open(f"{self.out}/s6p/clock_switch.json") as f:
            sw = json.load(f)
        self.assertEqual(len(sw), 30)

    def test_analysis_grades_every_system_row(self):
        p = subprocess.run([sys.executable, os.path.join(CODE, "analyze_eval3.py"), self.out, os.path.join(CODE, "eval3_plan.json")],
                           capture_output=True, text=True, timeout=300)
        self.assertEqual(p.returncode, 0, p.stderr[-1500:])
        with open(f"{self.out}/summary_eval3.json") as f:
            s = json.load(f)
        self.assertEqual(s["claims"]["n"], len(PLAN["systems"]))
        self.assertEqual(len(s["cells"]), sum(len(v) for v in PLAN["units"].values()))



PLAN2 = json.load(open(os.path.join(CODE, "eval3_plan2.json")))


class Eval3SecondSessionDryRun(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out, cls.p = dry("6p,6s,6c,6e,6g,6t")

    def test_markers_done(self):
        for st in ("6p", "6s", "6c", "6e", "6g", "6t"):
            self.assertTrue(os.path.exists(f"{self.out}/markers/{st}.DONE"), f"{st}: {self.p.stdout[-2500:]}")

    def test_prefill_sweep_units(self):
        u = units(self.out, "6s")
        self.assertEqual(len(u), 12)
        self.assertTrue(all(r.get("ok") for r in u.values()))
        r = u["r1_FI_1800"]
        self.assertEqual(r["applied"]["setting"], ["clk", 1800])
        self.assertIn("prefill_b1_32k", {p["name"] for p in r["phases"]})

    def test_grid_covers_plan_plus_second_stock(self):
        u = units(self.out, "6g")
        self.assertEqual(len(u), len(PLAN2["grid"]) + 1)
        self.assertIn("g_none_fp16_Triton_default_2", u)
        self.assertTrue(all(r.get("ok") for r in u.values()))

    def test_eco_units_and_quality(self):
        u = units(self.out, "6e")
        self.assertEqual(len([k for k in u if k.startswith("r")]), 3 * len(PLAN2["eco"]))
        self.assertIn("ppl_FI_fp8kv", u)
        self.assertEqual(u["r1_draft2_fp8_FI_1545"]["engine_kwargs"].get("kv_cache_dtype"), "fp8")

    def test_controller_log(self):
        with open(f"{self.out}/s6c/controller_log.json") as f:
            rows = json.load(f)
        self.assertEqual(len(rows), 14)
        self.assertTrue(rows[0]["choice"].startswith("ngram"))
        self.assertTrue(all(r["ok"] for r in rows))
        self.assertEqual([r["traffic"] for r in rows][5:11], ["drift"] * 6)
        u = units(self.out, "6c")
        st = u["static_ngram8_fp16_Triton_1800"]
        self.assertEqual(len([p for p in st["phases"] if p["name"].startswith("window_")]), 6)

    def test_window_prompts_are_offset(self):
        u = units(self.out, "6c")
        w1 = next(r for k, r in u.items() if k.startswith("w01_"))
        self.assertEqual(R_phase(w1, "window")["requests"], 16)


def R_phase(r, name):
    return next(p for p in r["phases"] if p["name"] == name)


if __name__ == "__main__":
    unittest.main()
