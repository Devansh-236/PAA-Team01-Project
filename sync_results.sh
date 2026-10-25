#!/bin/bash
# Copy run results from both GPU servers into ./results/ (safe to re-run; only new/changed files are copied).
#   bash sync_results.sh            # both servers
#   bash sync_results.sh turing     # L40S on turing only
#   bash sync_results.sh rtx        # RTX PRO 5000 only
# ssh asks for each server's password unless you use SSH keys. Environments, model weights and caches are NOT copied.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="$HERE/results"
SSH_OPTS="-o ConnectTimeout=20 -o ServerAliveInterval=30 ${SYNC_SSH_OPTS:-}"
WHICH="${1:-all}"

pull() {   # pull <user@host> <remote dir> <local dir>
    local host="$1" src="$2" dst="$3"
    mkdir -p "$dst"
    for sub in runs logs checks; do
        # *.sqlite = Nsight Systems' exported database (hundreds of MB; regenerable from the .nsys-rep that is kept)
        rsync -az --partial --exclude='*.sqlite' --exclude='.*.sqlite.*' -e "ssh $SSH_OPTS" "$host:$src/$sub/" "$dst/$sub/" 2>/dev/null && echo "  $sub/ synced"
    done
    scp $SSH_OPTS -q "$host:$src/*.ipynb" "$dst/" 2>/dev/null && echo "  notebooks synced"
}

if [ "$WHICH" = all ] || [ "$WHICH" = turing ]; then
    echo "== L40S (turing) -> $OUT/l40s_turing"
    pull cs3.406-a@turing.iiit.ac.in "/home/cs3.406-a/team01_PAA" "$OUT/l40s_turing"
fi
if [ "$WHICH" = all ] || [ "$WHICH" = rtx ]; then
    echo "== RTX PRO 5000 -> $OUT/rtxpro5000"
    pull team01@10.4.25.63 "/data/cs3406/team01/paa-project" "$OUT/rtxpro5000"
fi
echo "done: $(date)"; du -sh "$OUT"/* 2>/dev/null
