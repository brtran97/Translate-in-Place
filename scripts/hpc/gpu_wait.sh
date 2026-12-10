#!/usr/bin/env bash
# Read-only: the queue inputs for the training-GPU choice (plan 2026-12-10, B2: completion time). Submits nothing
# (sbatch --test-only only estimates). Safe on a login node.
#     bash scripts/hpc/gpu_wait.sh            # all candidates
# Per candidate GPU (courses-gpu: p100, v100-sxm2; gpu: a100, h200):
#   GPUs total / in use on nodes that are up, jobs pending for that type (and untyped "gpu:N" requests),
#   and Slurm's estimated start for the TRAINING job shape (24 h on courses-gpu, 8 h on gpu; 32G, 8 CPUs, 1 GPU).
# When Slurm gives no estimate, the table says so: use the fallback in the plan (pending for the type / its GPU
# count x the partition's median recent job length; that median is printed when sacct allows it).
set -euo pipefail
source "$(dirname "$0")/config.sh"
candidates=("$GPU_PARTITION p100 24:00:00" "$GPU_PARTITION v100-sxm2 24:00:00" "$BIG_GPU_PARTITION a100 08:00:00"
            "$BIG_GPU_PARTITION h200 08:00:00")
printf "%-12s %-10s %6s %6s %8s %9s  %s\n" partition gpu total in_use pending untyped "estimated start (training shape)"
for c in "${candidates[@]}"; do
    read -r part type tlimit <<<"$c"
    # GPUs on nodes that are up (not down/drained), from Gres and GresUsed
    read -r total used < <(sinfo -h -p "$part" -N -O "NodeList:30,Gres:40,GresUsed:60,StateCompact:12" 2>/dev/null \
        | awk -v t="$type" '$4 !~ /down|drain|fail|maint/ {
              if (match($2, "gpu:" t ":[0-9]+")) { split(substr($2, RSTART, RLENGTH), a, ":"); tot += a[3] }
              if (match($3, "gpu:" t ":[0-9]+")) { split(substr($3, RSTART, RLENGTH), b, ":"); use += b[3] } }
              END { print tot + 0, use + 0 }')
    pending=$(squeue -h -p "$part" -t PD -o "%b" 2>/dev/null | grep -c "gpu:$type" || true)
    untyped=$(squeue -h -p "$part" -t PD -o "%b" 2>/dev/null | grep -cE "gpu(:[0-9]+)?$" || true)
    est=$(sbatch --test-only --partition="$part" --account="$ACCOUNT" --gres="gpu:$type:1" --mem=32G \
          --cpus-per-task=8 --time="$tlimit" --wrap=true 2>&1 | grep -oE "to start at [^ ]+" | sed 's/to start at //' || true)
    printf "%-12s %-10s %6s %6s %8s %9s  %s\n" "$part" "$type" "$total" "$used" "$pending" "$untyped" "${est:-no estimate (use the fallback)}"
done
echo
echo "now: $(date +%Y-%m-%dT%H:%M:%S)"
for part in "$GPU_PARTITION" "$BIG_GPU_PARTITION"; do
    med=$(sacct -a -X -n -r "$part" -S "$(date -d "2 days ago" +%F)" -E now -s CD,TO -o Elapsed 2>/dev/null | awk 'NF {
              n = split($1, d, "-"); t = (n == 2 ? d[1] * 86400 : 0); s = (n == 2 ? d[2] : d[1]);
              k = split(s, h, ":"); v = (k == 3 ? h[1] * 3600 + h[2] * 60 + h[3] : h[1] * 60 + h[2]); print t + v }' \
          | sort -n | awk '{ a[NR] = $1 } END { if (NR) printf "%.1f h (n=%d)", a[int((NR + 1) / 2)] / 3600, NR; else print "n/a" }')
    echo "median recent job length on $part (last 2 days, finished/timed out): $med"
done
