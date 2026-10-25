import subprocess, hashlib, glob
print({f: hashlib.sha256(open(f, "rb").read()).hexdigest()[:16] for f in sorted(glob.glob("/content/paa/*"))})
rc1 = subprocess.call("bash /content/paa/setup.sh > /content/out/logs/setup.log 2>&1", shell=True)
print("setup rc", rc1, flush=True)
rc2 = subprocess.call("cd /content/paa && /content/env/bin/python run.py --stages 0 > /content/out/logs/batch_0.out 2>&1", shell=True) if rc1 == 0 else None
print("stage0 rc", rc2)
if rc1 != 0:
    open("/content/out/markers/0.FAILED", "w").write("setup failed, see logs/setup.log")
