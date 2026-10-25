# Re-run the stage-3 units whose prefill_2k was served from the prefix cache (pre-patch probe.py).
# Old raw files are moved aside, not deleted; run.py's resume logic then re-runs only those units.
import subprocess, datetime, os, json, glob, shutil
deadline = datetime.datetime(2026, 10, 26, 1, 29, tzinfo=datetime.timezone.utc).timestamp()
os.makedirs("/content/out/s3/raw_cachedprefill", exist_ok=True)
for f in sorted(glob.glob("/content/out/s3/raw/*.json")):
    d = json.load(open(f))
    if any(p["name"] == "prefill_2k" and p["metrics_delta"]["vllm:prefix_cache_hits"] > 0 for p in d.get("phases", [])):
        shutil.move(f, "/content/out/s3/raw_cachedprefill/")
        print("moved", os.path.basename(f))
rc = subprocess.call(f"cd /content/paa && PAA_DEADLINE={deadline} /content/env/bin/python run.py --stages 3 "
                     "> /content/out/logs/batch_s3fix.out 2>&1", shell=True)
print("s3fix rc", rc)
