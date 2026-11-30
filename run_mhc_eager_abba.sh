#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

card="${1:-4}"
repo="${2:-../TileOPs-mhc-output-check}"
experiment="${3:-eager}"
case "$experiment" in
    eager)
        toggle=TILEOPS_MHC_BOUND_EAGER
        export TILEOPS_MHC_CPP_PRE_ALLOCATOR=0
        ;;
    allocator)
        toggle=TILEOPS_MHC_CPP_PRE_ALLOCATOR
        export TILEOPS_MHC_BOUND_EAGER=1
        ;;
    *) printf 'Unknown A/B experiment: %s\n' "$experiment" >&2; exit 2 ;;
esac
git -C "$repo" rev-parse HEAD
test -f "$repo/src/tileops/ascend.py"

export ASCEND_RT_VISIBLE_DEVICES="$card"
export FGW_MHC_TILEOPS_REPO="$repo"
export TILEOPS_MHC_NATIVE_STORAGE_CHECK=1
export TILEOPS_MHC_POST_NATIVE_STORAGE_CHECK=1
export TILEOPS_MHC_NATIVE_OBSERVER=1
prefix="mhc-$experiment-abba-card$card-$(date +%Y%m%d-%H%M%S)-$$"
files=()
modes=(0 1 1 0)
for i in "${!modes[@]}"; do
    file="$prefix-round$((i + 1))-${experiment}${modes[i]}.csv"
    files+=("$file")
    env "$toggle=${modes[i]}" python bench_vllm_ascend.py \
        --backend tilelang --projection cube_full --tileops-spec --device npu:0 \
        --verify-mhc-stream --compare-tileops-dispatch --sweep-pairs 1 8 32 --output "$file"
done

python - "$prefix-results.csv" "${files[@]}" <<'PY'
import csv
from math import isfinite
from statistics import mean
import sys

shapes = ((1, 1280), (2, 1920), (4, 2560))
counts = (1, 8, 32)
paths = ("tileops_public", "tileops_kernel")
orders = ("forward", "reverse")
expected = {(b, h, n, path, order) for b, h in shapes for n in counts
            for path in paths for order in orders}

def read(path):
    timings = {}
    with open(path, newline="") as source:
        for row in csv.DictReader(source):
            key = (int(row["batch"]), int(row["hidden"]), int(row["pairs_per_event"]),
                   row["projection"], row["order"])
            elapsed = float(row["pair_us"])
            if key in timings or not isfinite(elapsed) or elapsed <= 0:
                raise ValueError(f"Invalid or duplicate timing in {path}: {key}")
            timings[key] = elapsed
    if timings.keys() != expected:
        raise ValueError(f"Missing or unexpected timings in {path}")
    return timings

off_first, on_first, on_second, off_second = map(read, sys.argv[2:])
with open(sys.argv[1], "w", newline="") as output:
    writer = csv.writer(output)
    writer.writerow(("batch", "hidden", "pairs_per_event", "public_off_us", "public_on_us",
                     "public_saved_ab_us", "public_saved_ba_us", "public_saved_mean_us",
                     "kernel_off_us", "kernel_on_us", "gap_saved_mean_us"))
    for b, h in shapes:
        for n in counts:
            def latency(run, path):
                return mean(run[b, h, n, path, order] for order in orders)

            public_off = mean(latency(run, "tileops_public") for run in (off_first, off_second))
            public_on = mean(latency(run, "tileops_public") for run in (on_first, on_second))
            kernel_off = mean(latency(run, "tileops_kernel") for run in (off_first, off_second))
            kernel_on = mean(latency(run, "tileops_kernel") for run in (on_first, on_second))
            saved_ab = latency(off_first, "tileops_public") - latency(on_first, "tileops_public")
            saved_ba = latency(off_second, "tileops_public") - latency(on_second, "tileops_public")
            saved = mean((saved_ab, saved_ba))
            values = (public_off, public_on, saved_ab, saved_ba, saved,
                      kernel_off, kernel_on, saved - (kernel_off - kernel_on))
            writer.writerow((b, h, n, *(f"{value:.3f}" for value in values)))
PY
cat "$prefix-results.csv"
