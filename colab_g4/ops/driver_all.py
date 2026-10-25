import subprocess, datetime
deadline = datetime.datetime(2026, 10, 26, 1, 29, tzinfo=datetime.timezone.utc).timestamp()
rc = subprocess.call(f"cd /content/paa && PAA_DEADLINE={deadline} /content/env/bin/python run.py --stages 0,1,1b,2,3,4 "
                     "> /content/out/logs/batch_all.out 2>&1", shell=True)
print("chain rc", rc)
