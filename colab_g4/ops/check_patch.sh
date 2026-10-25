#!/bin/bash
# wait until a stage-3 unit that started after the probe.py patch (swapped ~18:58Z) has finished, then print its prefill metrics
CFG=$1
for i in $(seq 1 40); do
  OUT=$(perl -e 'alarm shift; exec @ARGV' 60 ssh -F $CFG colab-runtime 'cd /content/out/s3/raw && for f in $(ls -t *.json | head -3); do [ $(stat -c %Y $f) -gt $(date -d "2026-10-25 19:00:30" +%s) ] && /content/env/bin/python -c "
import json,sys; d=json.load(open(sys.argv[1]))
for p in d.get(\"phases\",[]):
    if p[\"name\"]==\"prefill_2k\": m=p[\"metrics_delta\"]; print(sys.argv[1], \"hits\", m[\"vllm:prefix_cache_hits\"], \"queries\", m[\"vllm:prefix_cache_queries\"], \"tok/s\", p.get(\"prompt_tokens\",0)/p[\"dur\"])
" $f; done' 2>/dev/null)
  if echo "$OUT" | grep -q hits; then echo "$OUT"; exit 0; fi
  sleep 30
done
echo "timed out"
