#!/bin/bash
# watch.sh <marker-name> : poll until /content/out/markers/<name>.DONE or .FAILED exists; print run.log tail on changes
S=paa-g4; M=$1; D=$(dirname "$0"); last=""
while true; do
  L=$(colab ls -s $S /content/out/markers 2>/dev/null)
  if colab download -s $S /content/out/run.log $D/mon_run.log >/dev/null 2>&1; then
    t=$(tail -1 $D/mon_run.log); [ "$t" != "$last" ] && { echo "$t" | cut -c1-220; last="$t"; }
  fi
  echo "$L" | grep -qE "^$M\.(DONE|FAILED)$" && { echo "MARKER: $(echo "$L" | grep -E "^$M\.")"; break; }
  colab sessions 2>/dev/null | grep -q paa-g4 || { echo "SESSION GONE"; break; }
  sleep 45
done
