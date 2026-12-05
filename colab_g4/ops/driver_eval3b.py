# Eval 3 second session: pinned setup, preflight, then prefill sweep, closed loop, eco mode and the lossless grid (resumable; re-running
# skips units whose raw result is already there). The budget deadline keeps the run inside the 12 GPU-hour allowance.
#   upload colab_g4/*.py, *.sh, policy/, policy_c.pkl, eval3_plan*.json, serve_prompts.json to /content/paa, then
#   colab exec -s paa-e3b --timeout 30600 -f colab_g4/ops/driver_eval3b.py   (in the background)
import hashlib, glob, os, subprocess, time
for d in ("/content/out/logs", "/content/out/markers", "/content/out/env"):
    os.makedirs(d, exist_ok=True)
print({f: hashlib.sha256(open(f, "rb").read()).hexdigest()[:16]
       for f in sorted(glob.glob("/content/paa/*.py") + glob.glob("/content/paa/*.sh") + glob.glob("/content/paa/*.json") + glob.glob("/content/paa/*.pkl") + glob.glob("/content/paa/policy/*.py"))}, flush=True)
budget_h = float(os.environ.get("PAA_EVAL3_BUDGET_H", "7.5"))
deadline = time.time() + budget_h * 3600
rc1 = subprocess.call("bash /content/paa/setup_eval2.sh > /content/out/logs/setup_eval3b.log 2>&1", shell=True)
print("setup rc", rc1, flush=True)
if rc1 != 0:
    open("/content/out/markers/6p.FAILED", "w").write("setup failed, see logs/setup_eval3b.log")
else:
    rc2 = subprocess.call(f"cd /content/paa && PAA_DEADLINE={deadline} /content/env/bin/python eval3.py "
                          "--stages 6p,6s,6c,6e,6g,6t > /content/out/logs/batch_eval3b.out 2>&1", shell=True)
    print("eval3 rc", rc2, flush=True)
