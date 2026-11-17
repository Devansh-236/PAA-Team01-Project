import json, os, sys, tempfile, unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import passrate  # noqa: E402


class ExtractCode(unittest.TestCase):
    def test_takes_the_python_block(self):
        self.assertEqual(passrate.extract_code("blah\n```python\nx=1\n```\n"), "x=1\n")

    def test_no_fence_returns_raw_text(self):
        self.assertEqual(passrate.extract_code("x = 2"), "x = 2")

    def test_truncated_fence_keeps_what_was_written(self):
        self.assertEqual(passrate.extract_code("```python\nx=1\ny=2"), "x=1\ny=2")


class RunOne(unittest.TestCase):
    def test_pass(self):
        self.assertEqual(passrate.run_one("def f():\n    return 2", "assert f() == 2", python=sys.executable), "pass")

    def test_fail(self):
        self.assertEqual(passrate.run_one("def f():\n    return 2", "assert f() == 3", python=sys.executable), "fail")

    def test_missing_module_is_env_error(self):
        self.assertEqual(passrate.run_one("import not_a_module_xyz", "pass", python=sys.executable), "env_error")

    def test_timeout(self):
        self.assertEqual(passrate.run_one("while True:\n    pass", "", timeout_s=1, python=sys.executable), "timeout")


class RunOneRobustness(unittest.TestCase):
    def test_huge_stdout_is_discarded(self):
        self.assertEqual(passrate.run_one("print('x' * 20_000_000)", "pass", python=sys.executable), "pass")

    def test_timeout_kills_grandchildren(self):
        d = tempfile.mkdtemp()
        pidf = os.path.join(d, "pid")
        code = ("import subprocess, sys\n"
                f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\nopen({pidf!r}, 'w').write(str(p.pid))\n"
                "while True:\n    pass")
        self.assertEqual(passrate.run_one(code, "", timeout_s=2, python=sys.executable), "timeout")
        import time
        time.sleep(0.5)
        pid = int(open(pidf).read())
        try:
            os.kill(pid, 0)
            alive = True
        except OSError:
            alive = False
        self.assertFalse(alive)


class ScoreAll(unittest.TestCase):
    def test_slow_tests_get_a_longer_serial_retry_for_reference_and_model_alike(self):
        d = tempfile.mkdtemp()
        os.makedirs(f"{d}/workload")
        os.makedirs(f"{d}/s5d/raw")
        t = "import time\ntime.sleep(1.5)\nassert f() == 2"
        probs = [{"id": 0, "before": "def f():\n    return 1", "after": "def f():\n    return 2", "tests": t}]
        with open(f"{d}/workload/edit_problems.json", "w") as f:
            json.dump(probs, f)
        with open(f"{d}/s5d/raw/r1_none_fp16kv.json", "w") as f:
            json.dump({"ok": True, "phases": [{"name": "edit_b1", "outputs": {"0": "```python\ndef f():\n    return 2\n```"}}]}, f)
        res = passrate.score_all(d, python=sys.executable, timeout_s=1)
        self.assertEqual(res["runnable_ids"], [0])
        self.assertEqual(res["units"]["s5d/r1_none_fp16kv/edit_b1"]["pass"], 1)

    def test_runnable_subset_comes_from_reference_solutions(self):
        d = tempfile.mkdtemp()
        os.makedirs(f"{d}/workload")
        os.makedirs(f"{d}/s5d/raw")
        probs = [{"id": 0, "before": "def f():\n    return 1", "after": "def f():\n    return 2", "tests": "assert f() == 2"},
                 {"id": 1, "before": "", "after": "import not_a_module_xyz", "tests": "pass"}]
        json.dump(probs, open(f"{d}/workload/edit_problems.json", "w"))
        unit = {"ok": True, "phases": [{"name": "edit_b1", "outputs": {"0": "```python\ndef f():\n    return 2\n```", "1": "x"}}]}
        json.dump(unit, open(f"{d}/s5d/raw/r1_none_fp16kv.json", "w"))
        res = passrate.score_all(d, python=sys.executable)
        self.assertEqual(res["runnable_ids"], [0])
        u = res["units"]["s5d/r1_none_fp16kv/edit_b1"]
        self.assertEqual((u["pass"], u["n"]), (1, 1))
        self.assertTrue(os.path.exists(f"{d}/s5t/passrate.json"))

    def test_problem_whose_tests_already_pass_on_before_is_not_runnable(self):
        d = tempfile.mkdtemp()
        os.makedirs(f"{d}/workload")
        probs = [{"id": 0, "before": "def f():\n    return 2", "after": "def f():\n    return 2", "tests": "def test_f():\n    assert f() == 3"}]
        with open(f"{d}/workload/edit_problems.json", "w") as f:
            json.dump(probs, f)
        res = passrate.score_all(d, python=sys.executable)
        self.assertEqual(res["runnable_ids"], [])
        self.assertEqual(res["reference_before"][0], "pass")


if __name__ == "__main__":
    unittest.main()
