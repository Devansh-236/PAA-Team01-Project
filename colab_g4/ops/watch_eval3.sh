#!/bin/bash
# watch_eval3.sh [dir] [session]: poll the Eval 3 run until its batch END marker (or a preflight failure); print run.log lines as they change
S=${2:-paa-e3}; D=${1:-$(dirname "$0")}; last=""
while true; do
  L=$(colab ls -s $S /content/out/markers 2>/dev/null)
  if colab download -s $S /content/out/run.log $D/mon_run_e3.log >/dev/null 2>&1; then
    t=$(tail -1 $D/mon_run_e3.log); [ "$t" != "$last" ] && { echo "$t" | cut -c1-220; last="$t"; }
  fi
  echo "$L" | grep -qE "^BATCH_eval3_.*\.END$|^6p\.FAILED$" && { echo "MARKERS: $(echo $L)"; break; }
  colab sessions 2>/dev/null | grep -q $S || { echo "SESSION GONE"; break; }
  sleep 60
done
