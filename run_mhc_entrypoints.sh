#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

card="${1:-4}"
mode="${4:-all}"
case "$mode" in
    all|tilelang) default_candidate=../TileOPs-mhc-clean ;;
    native) default_candidate=../TileOPs-mhc-output-check ;;
    *) printf 'Usage: %s [card] [candidate checkout] [original checkout] [all|native|tilelang]\n' "$0" >&2; exit 2 ;;
esac
candidate="${2:-$default_candidate}"
baseline="${3:-../TileOPs-mhc-baseline}"
for repo in "$candidate" "$baseline"; do
    printf 'TileOPs checkout %s at %s\n' "$repo" "$(git -C "$repo" rev-parse HEAD)"
    test -f "$repo/src/tileops/ascend.py"
done

prefix="manifest-entrypoints-card$card-$(date +%Y%m%d-%H%M%S)-$$"
if [[ "$mode" != all ]]; then
    original=8a6fa75f084a9196b79e2236e8e20c4eeb1e6b21
    if [[ "$(git -C "$baseline" rev-parse HEAD)" != "$original" ]]; then
        printf 'Expected the original TileOPs revision %s in %s\n' "$original" "$baseline" >&2
        exit 2
    fi
    enabled=0
    if [[ "$mode" == native ]]; then
        enabled=1
        for feature in TILEOPS_MHC_CPP_PRE_RUNNER TILEOPS_MHC_CPP_POST_RUNNER TILEOPS_MHC_NATIVE_RESULT_CHECK; do
            if ! git -C "$candidate" grep -q "$feature" HEAD -- src/tileops; then
                printf 'TileOPs candidate lacks %s: %s\n' "$feature" "$candidate" >&2
                exit 2
            fi
        done
    elif [[ "$(git -C "$candidate" rev-parse HEAD)" != 15d43bf* ]]; then
        printf 'Expected the TileLang-only revision 15d43bf in %s\n' "$candidate" >&2
        exit 2
    fi
    export ASCEND_RT_VISIBLE_DEVICES="$card"
    export TILEOPS_MHC_PRE_K512=0 TILEOPS_MHC_SIMD_PRE_REDUCE=0 TILEOPS_MHC_PRE_SKIP_PADDING=0
    export TILEOPS_MHC_PRE_VALID_ROW_STORES=0 TILEOPS_MHC_PRE_HOIST_WEIGHTS=0 TILEOPS_MHC_CPP_PRE_ALLOCATOR=0

    run_public() {
        local tag="$1" repo="$2" enabled="$3"
        printf 'Round %s, TileOPs %s\n' "$round" "$tag"
        FGW_MHC_TILEOPS_REPO="$repo" TILEOPS_MHC_CPP_PRE_RUNNER="$enabled" \
            TILEOPS_MHC_CPP_POST_RUNNER="$enabled" TILEOPS_MHC_NATIVE_RESULT_CHECK="$enabled" \
            TILEOPS_MHC_NATIVE_STORAGE_CHECK="$enabled" TILEOPS_MHC_POST_NATIVE_STORAGE_CHECK="$enabled" \
            TILEOPS_MHC_NATIVE_OBSERVER="$enabled" TILEOPS_MHC_BOUND_EAGER="$enabled" \
            python bench_vllm_ascend.py --backend tilelang --projection cube_full --tileops-spec \
                --device npu:0 --sweep-pairs 1 8 32 --verify-mhc-stream \
                --output "$prefix-$tag-round$round-tilelang.csv"
    }
    for round in 1 2 3 4; do
        if ((round % 2 == 1)); then
            run_public candidate "$candidate" "$enabled"
            run_public baseline "$baseline" 0
        else
            run_public baseline "$baseline" 0
            run_public candidate "$candidate" "$enabled"
        fi
    done
    if [[ "$mode" == tilelang ]]; then
        FGW_MHC_TILEOPS_REPO="$candidate" FGW_MHC_MANIFEST_LOCAL_ONLY=0 FGW_MHC_MANIFEST_PROJECTION=cube_full \
            FGW_MHC_TIMING_PREFIX="$prefix-public" FGW_MHC_COMPARE_PADDING_B4=0 \
            TILEOPS_MHC_CPP_PRE_RUNNER=0 TILEOPS_MHC_CPP_POST_RUNNER=0 TILEOPS_MHC_NATIVE_RESULT_CHECK=0 \
            FGW_MHC_VLLM_SWEEP_WINDOWS=0 FGW_MHC_VLLM_TIMING_DIAGNOSTICS=0 FGW_MHC_VLLM_TIMELINE=0 \
            bash run_tileops_spec_vllm.sh "$card" validate-manifest
    fi
else
    FGW_MHC_TILEOPS_REPO= FGW_MHC_MANIFEST_LOCAL_ONLY=0 FGW_MHC_MANIFEST_PROJECTION=tileops_tuned FGW_MHC_CPP_PRE_ALLOCATOR=0 \
        FGW_MHC_TIMING_PREFIX="$prefix-fgw" bash run_tileops_spec_vllm.sh "$card" validate-manifest
    FGW_MHC_TILEOPS_REPO="$candidate" FGW_MHC_MANIFEST_LOCAL_ONLY=1 FGW_MHC_MANIFEST_PROJECTION=cube_full \
        FGW_MHC_TIMING_PREFIX="$prefix-candidate" bash run_tileops_spec_vllm.sh "$card" validate-manifest
    FGW_MHC_TILEOPS_REPO="$baseline" FGW_MHC_MANIFEST_LOCAL_ONLY=1 FGW_MHC_MANIFEST_PROJECTION=cube_full \
        FGW_MHC_TIMING_PREFIX="$prefix-baseline" bash run_tileops_spec_vllm.sh "$card" validate-manifest
fi

python - "$prefix" "$mode" <<'PY'
import csv
from statistics import mean, median
import sys

prefix, mode = sys.argv[1:]
shapes = ((1, 1280), (2, 1920), (4, 2560))
counts = (1, 8, 32)
orders = ("forward", "reverse")
keys = [(b, h, n) for b, h in shapes for n in counts]

def load(path):
    with open(path, newline="") as source:
        rows = {(int(r["batch"]), int(r["hidden"]), int(r["pairs_per_event"]), r["order"]):
                float(r["pair_us"]) for r in csv.DictReader(source)}
    if set(rows) != {(*key, order) for key in keys for order in orders}:
        raise ValueError(f"Incomplete or unexpected workload timings: {path}")
    return {key: mean(rows[(*key, order)] for order in orders) for key in keys}

with open(f"{prefix}-results.csv", "w", newline="") as output:
    writer = csv.writer(output)
    writer.writerow(("comparison", "batch", "hidden", "pairs_per_event", "candidate_us",
                     "baseline_us", "speedup_median", "speedup_min", "speedup_max", "wins", "rounds"))
    comparisons = [("tileops_candidate_vs_original", "candidate", "baseline", "tilelang")]
    if mode == "all":
        comparisons.insert(0, ("fgw_vs_vllm", "fgw", "fgw", "vllm"))
    elif mode == "tilelang":
        comparisons.append(("tileops_public_vs_vllm", "public", "public", "vllm"))
    for label, our_tag, base_tag, base_backend in comparisons:
        trials = [(load(f"{prefix}-{our_tag}-round{i}-tilelang.csv"),
                   load(f"{prefix}-{base_tag}-round{i}-{base_backend}.csv")) for i in range(1, 5)]
        for key in keys:
            ours = [a[key] for a, _ in trials]
            baselines = [b[key] for _, b in trials]
            ratios = [b / a for a, b in zip(ours, baselines, strict=True)]
            writer.writerow((label, *key, f"{median(ours):.3f}", f"{median(baselines):.3f}",
                             f"{median(ratios):.3f}", f"{min(ratios):.3f}", f"{max(ratios):.3f}",
                             sum(r > 1 for r in ratios), len(ratios)))
PY
cat "$prefix-results.csv"
