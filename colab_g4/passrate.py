# CanItEdit pass rate: run each model-edited file against the problem's hidden tests (VM CPU, subprocess + timeout).
#   python passrate.py <out dir>      -> <out>/s5t/passrate.json
# Only problems whose reference `after` solution passes in this Python, and whose unedited `before` does not, are counted
# ("runnable subset"): a missing library on the VM shows up as a smaller denominator, never as a model failure, and a
# test that never runs its checks (a few CanItEdit tests define test_ functions without calling them) is excluded.
import glob, json, os, re, shutil, signal, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

STAGES_WITH_EDITS = ("s5d", "s5e", "s5f", "s5g")


def extract_code(text):
    """Last ```python block, else last ``` block, else an unterminated opening fence, else the raw text."""
    for pat in (r"```python[^\n]*\n(.*?)```", r"```[^\n]*\n(.*?)```"):
        blocks = re.findall(pat, text, re.S)
        if blocks:
            return blocks[-1]
    m = re.search(r"```(?:python)?[^\n]*\n(.*)$", text, re.S)   # truncated answer: fence opened, never closed
    return m.group(1) if m else text


def run_one(code, tests, timeout_s=30, python="python3"):
    """Returns 'pass' | 'fail' | 'timeout' | 'env_error' (a library the test or code imports is missing).
    Runs in its own process group (a timeout kills grandchildren too), stdout discarded, stderr capped, one BLAS thread
    (so parallel scoring cannot starve a test into a false timeout)."""
    d = tempfile.mkdtemp(prefix="cie_")
    try:
        path, errp = os.path.join(d, "prog.py"), os.path.join(d, "stderr.txt")
        with open(path, "w") as f:
            f.write(code + "\n\n" + tests + "\n")
        env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        with open(errp, "wb") as ef:
            p = subprocess.Popen([python, "-I", path], cwd=d, stdout=subprocess.DEVNULL, stderr=ef, env=env, start_new_session=True)
            try:
                rc = p.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except Exception:
                    p.kill()
                p.wait()
                return "timeout"
        if rc == 0:
            return "pass"
        with open(errp, "rb") as ef:
            err = ef.read(65536).decode("utf-8", "replace")
        if "ModuleNotFoundError" in err or "ImportError" in err:
            return "env_error"
        return "fail"
    finally:
        shutil.rmtree(d, ignore_errors=True)


def run_robust(code, tests, timeout_s=30, python="python3"):
    """A timeout gets one serial retry with 3x the limit, so CPU contention never turns a slow pass into a fail."""
    r = run_one(code, tests, timeout_s, python)
    return run_one(code, tests, 3 * timeout_s, python) if r == "timeout" else r


def score_all(out_dir, problems_path=None, python="python3", timeout_s=30):
    problems_path = problems_path or f"{out_dir}/workload/edit_problems.json"
    with open(problems_path) as f:
        probs = {int(p["id"]): p for p in json.load(f)}
    reference = {i: run_robust(p["after"], p["tests"], timeout_s, python) for i, p in sorted(probs.items())}
    # a test that already passes on the unedited file cannot tell a good edit from no edit
    reference_before = {i: run_robust(p["before"], p["tests"], timeout_s, python) for i, p in sorted(probs.items())}
    runnable = [i for i, s in reference.items() if s == "pass" and reference_before[i] != "pass"]
    jobs, todo = {}, []   # identical (problem, code) pairs are run once: speculative outputs mostly equal the baseline's
    units = {}
    for st in STAGES_WITH_EDITS:
        for path in sorted(glob.glob(f"{out_dir}/{st}/raw/*.json")):
            with open(path) as f:
                r = json.load(f)
            for ph in r.get("phases", []):
                outs = ph.get("outputs")
                if not isinstance(outs, dict):
                    continue
                per = {}
                for sid, text in outs.items():
                    i = int(sid)
                    if i in runnable:
                        job = (i, extract_code(text))
                        if job not in jobs:
                            jobs[job] = None
                            todo.append(job)
                        per[i] = job
                units[f"{st}/{os.path.basename(path)[:-5]}/{ph['name']}"] = per
    with ThreadPoolExecutor(max_workers=max(2, min(32, os.cpu_count() or 2))) as ex:
        for job, status in zip(todo, ex.map(lambda j: run_one(j[1], probs[j[0]]["tests"], timeout_s, python), todo)):
            jobs[job] = status
    for job in [j for j, st in jobs.items() if st == "timeout"]:   # serial retry, longer limit (same rule as the references)
        jobs[job] = run_one(job[1], probs[job[0]]["tests"], 3 * timeout_s, python)
    for key, per in list(units.items()):
        st_per = {i: jobs[job] for i, job in per.items()}
        units[key] = {"pass": sum(v == "pass" for v in st_per.values()), "n": len(st_per), "per_id": st_per}
    res = {"runnable_ids": runnable, "reference": reference, "reference_before": reference_before, "units": units}
    os.makedirs(f"{out_dir}/s5t", exist_ok=True)
    with open(f"{out_dir}/s5t/passrate.json", "w") as f:
        json.dump(res, f, indent=1)
    return res


if __name__ == "__main__":
    r = score_all(sys.argv[1])
    print(f"runnable {len(r['runnable_ids'])}/{len(r['reference'])};",
          ", ".join(f"{k}: {v['pass']}/{v['n']}" for k, v in sorted(r["units"].items())[:12]))
