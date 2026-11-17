import json, os, subprocess, sys, tempfile, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)


class ProbeNvtxRange(unittest.TestCase):
    def test_ctx_range_opens_after_the_fill(self):
        d = tempfile.mkdtemp()
        ids = os.path.join(d, "ids.json")
        json.dump(list(range(1000, 21000)), open(ids, "w"))
        cfg = dict(model="x", warmup=False, nvtx=True, long_ids_path=ids,
                   phases=[{"name": "ctx_b2_8k", "kind": "ctx", "batch": 2, "ctx": 8000, "decode_len": 8, "secs": 1, "seed": 1}])
        cp, op, log = os.path.join(d, "cfg.json"), os.path.join(d, "out.json"), os.path.join(d, "nvtx.jsonl")
        json.dump(cfg, open(cp, "w"))
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([os.path.join(CODE, "fake_vllm"), os.path.join(HERE, "fake_torch")]),
                   PAA_TIME_SCALE="0.01", FAKE_NVTX_LOG=log)
        subprocess.run([sys.executable, os.path.join(CODE, "probe.py"), cp, op], env=env, check=True, capture_output=True)
        out = json.load(open(op))
        fill = next(p for p in out["phases"] if p["name"] == "ctx_b2_8k_fill")
        push = next(json.loads(l) for l in open(log) if json.loads(l)["ev"] == "push")
        self.assertEqual(push["name"], "ctx_b2_8k")
        self.assertGreaterEqual(push["t"], fill["t_end"])


if __name__ == "__main__":
    unittest.main()
