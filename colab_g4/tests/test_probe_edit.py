import json, os, subprocess, sys, tempfile, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)


def run_probe(phases, extra=None):
    d = tempfile.mkdtemp()
    prompts = [{"id": i, "prompt": f"Instruction: change {i}\n\n```python\nx = {i}\n```"} for i in range(3)]
    pp = os.path.join(d, "prompts.json")
    json.dump(prompts, open(pp, "w"))
    for ph in phases:
        ph.setdefault("prompts_path", pp)
    cfg = dict(model="x", phases=phases, warmup=False, **(extra or {}))
    cp, op = os.path.join(d, "cfg.json"), os.path.join(d, "out.json")
    json.dump(cfg, open(cp, "w"))
    env = dict(os.environ, PYTHONPATH=os.path.join(CODE, "fake_vllm"), PAA_TIME_SCALE="0.01")
    subprocess.run([sys.executable, os.path.join(CODE, "probe.py"), cp, op], env=env, check=True, capture_output=True)
    return json.load(open(op))


class ProbeEditPhase(unittest.TestCase):
    def test_edit_b1_keeps_one_output_per_problem(self):
        out = run_probe([{"name": "edit_b1", "kind": "edit", "n": 3, "batch": 1, "max_tokens": 64, "keep_outputs": True}])
        self.assertTrue(out["ok"], out.get("error"))
        ph = next(p for p in out["phases"] if p["name"] == "edit_b1")
        self.assertEqual(ph["requests"], 3)
        self.assertEqual(set(ph["outputs"]), {"0", "1", "2"})
        self.assertGreater(ph["output_tokens"], 0)
        self.assertIn("```python", ph["outputs"]["1"])

    def test_fill_first_records_a_fill_phase_before_the_timed_window(self):
        out = run_probe([{"name": "edit_b2", "kind": "edit", "n": 3, "batch": 2, "max_tokens": 64, "fill_first": True}])
        self.assertTrue(out["ok"], out.get("error"))
        names = [p["name"] for p in out["phases"]]
        self.assertEqual(names, ["edit_b2_fill", "edit_b2"])
        self.assertEqual(out["phases"][0]["kind"], "prefill_long")


if __name__ == "__main__":
    unittest.main()
