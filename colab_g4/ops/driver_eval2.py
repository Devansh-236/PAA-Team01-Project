# Eval 2 chain on the Colab G4 VM: pinned setup, then every Eval 2 stage in priority order (resumable; re-running skips done units).
#   colab exec -s paa-e2 --timeout 36000 -f colab_g4/ops/driver_eval2.py   (in the background)
import hashlib, glob, os, subprocess, time
for d in ("/content/out/logs", "/content/out/markers", "/content/out/env"):
    os.makedirs(d, exist_ok=True)
print({f: hashlib.sha256(open(f, "rb").read()).hexdigest()[:16] for f in sorted(glob.glob("/content/paa/*.py") + glob.glob("/content/paa/*.sh"))}, flush=True)
deadline = time.time() + 9 * 3600
rc1 = subprocess.call("bash /content/paa/setup_eval2.sh > /content/out/logs/setup_eval2.log 2>&1", shell=True)
print("setup rc", rc1, flush=True)
if rc1 != 0:
    open("/content/out/markers/5p.FAILED", "w").write("setup failed, see logs/setup_eval2.log")
else:
    rc2 = subprocess.call(f"cd /content/paa && PAA_DEADLINE={deadline} /content/env/bin/python eval2.py "
                          "--stages 5p,5a,5b,5d,5e,5f,5g,5t,5c > /content/out/logs/batch_eval2.out 2>&1", shell=True)
    print("eval2 rc", rc2, flush=True)
