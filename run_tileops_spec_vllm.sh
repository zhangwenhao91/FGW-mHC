#!/usr/bin/env bash
# Run both native stages and the full pair with the TileOPs MHC manifest settings.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

card="${1:-4}"
requested_mode="${2:-all}"
case "${2:-all}" in
    all) modes=(stages pair); projection=cube_full; label=tileops-spec ;;
    tuned-pair) modes=(pair); projection=tileops_tuned; label=tileops-spec-tuned ;;
    profile-b4) modes=(profile); projection=cube_full; label=tileops-spec ;;
    tileops-dispatch-manifest) modes=(sweep); projection=cube_full; label="tileops-dispatch-$(date +%Y%m%d-%H%M%S)-$$" ;;
    tileops-dispatch-b4) modes=(sweep); projection=cube_full; label=tileops-spec-dispatch-b4 ;;
    vllm-scheduler-b4) modes=(sweep); projection=cube_full; label="vllm-scheduler-$(date +%Y%m%d-%H%M%S)-$$" ;;
    vllm-sweep-windows)
        rounds="${3:-8}"
        if [[ ! "$rounds" =~ ^[1-9][0-9]?$ ]]; then
            echo "vllm-sweep-windows requires 1 to 99 rounds" >&2
            exit 2
        fi
        modes=()
        for ((round=1; round<=rounds; round++)); do
            modes+=("$round")
        done
        projection=cube_full
        label="vllm-windows-card$card-$(date +%Y%m%d-%H%M%S)-$$"
        export FGW_MHC_VLLM_SWEEP_WINDOWS=1
        ;;
    sweep-b4) modes=(sweep); projection=cube_full; label=tileops-spec ;;
    post-runner-ab-b2|pre-runner-ab-b2|simd-pre-ab-b2|k512-pre-ab-b4|padding-pre-ab-b4)
        export ASCEND_RT_VISIBLE_DEVICES="$card"
        export FGW_MHC_TILEOPS_REPO="${FGW_MHC_TILEOPS_REPO:-../TileOPs-mhc-output-check}"
        export TILEOPS_MHC_NATIVE_STORAGE_CHECK=1 TILEOPS_MHC_POST_NATIVE_STORAGE_CHECK=1
        export TILEOPS_MHC_NATIVE_OBSERVER=1 TILEOPS_MHC_BOUND_EAGER=1
        export TILEOPS_MHC_CPP_PRE_ALLOCATOR=1 TILEOPS_MHC_NATIVE_RESULT_CHECK=1
        if [[ "$requested_mode" != post-runner-ab-b2 ]]; then
            export TILEOPS_MHC_CPP_POST_RUNNER=1
        fi
        if [[ "$requested_mode" != post-runner-ab-b2 && "$requested_mode" != pre-runner-ab-b2 ]]; then
            export TILEOPS_MHC_CPP_PRE_RUNNER=1
        fi
        batch=2
        if [[ "$requested_mode" == *-b4 ]]; then
            batch=4
            export TILEOPS_MHC_SIMD_PRE_REDUCE=0
        fi
        if [[ "$requested_mode" == padding-pre-ab-b4 ]]; then
            export TILEOPS_MHC_PRE_K512=0
        fi
        output="tileops-${requested_mode%-b[24]}-card$card-$(date +%Y%m%d-%H%M%S)-$$.csv"
        printf 'TileOPs revision %s, output %s\n' "$(git -C "$FGW_MHC_TILEOPS_REPO" rev-parse HEAD)" "$output"
        exec python bench_vllm_ascend.py --backend tilelang --projection cube_full --device npu:0 \
            --tileops-spec --batch "$batch" --sweep-pairs 1 --verify-mhc-stream "--$requested_mode" --output "$output"
        ;;
    validate-native-baseline)
        export FGW_MHC_COMPARE_PADDING_B4=0 FGW_MHC_VLLM_SWEEP_WINDOWS=0
        export FGW_MHC_VLLM_TIMING_DIAGNOSTICS=0 FGW_MHC_VLLM_TIMELINE=0
        export TILEOPS_MHC_PRE_K512=0 TILEOPS_MHC_SIMD_PRE_REDUCE=0
        export TILEOPS_MHC_PRE_SKIP_PADDING=0 TILEOPS_MHC_PRE_VALID_ROW_STORES=0
        export TILEOPS_MHC_PRE_HOIST_WEIGHTS=0
        ;&
    validate-native-manifest|validate-padding-b4|validate-valid-row-stores-b4|validate-hoisted-weights-b4)
        repo="${FGW_MHC_TILEOPS_REPO:-../TileOPs-mhc-output-check}"
        for feature in TILEOPS_MHC_CPP_PRE_RUNNER TILEOPS_MHC_CPP_POST_RUNNER TILEOPS_MHC_NATIVE_RESULT_CHECK; do
            if ! git -C "$repo" grep -q "$feature" HEAD -- src/tileops; then
                printf 'TileOPs checkout lacks %s: %s\n' "$feature" "$repo" >&2
                exit 2
            fi
        done
        export TILEOPS_MHC_CPP_PRE_RUNNER=1 TILEOPS_MHC_CPP_POST_RUNNER=1 TILEOPS_MHC_NATIVE_RESULT_CHECK=1
        if [[ "$requested_mode" != validate-native-manifest && "$requested_mode" != validate-native-baseline ]]; then
            export FGW_MHC_COMPARE_PADDING_B4=1
            export FGW_MHC_COMPARE_HOISTED_WEIGHTS=0 TILEOPS_MHC_PRE_HOIST_WEIGHTS=0
            if [[ "$requested_mode" == validate-valid-row-stores-b4 ]]; then
                export FGW_MHC_COMPARE_VALID_ROW_STORES=1 TILEOPS_MHC_PRE_SKIP_PADDING=0
            elif [[ "$requested_mode" == validate-hoisted-weights-b4 ]]; then
                export FGW_MHC_COMPARE_HOISTED_WEIGHTS=1 FGW_MHC_COMPARE_VALID_ROW_STORES=0
                export TILEOPS_MHC_PRE_SKIP_PADDING=0 TILEOPS_MHC_PRE_VALID_ROW_STORES=0
            else
                export FGW_MHC_COMPARE_VALID_ROW_STORES=0 TILEOPS_MHC_PRE_VALID_ROW_STORES=0
            fi
            export TILEOPS_MHC_PRE_K512=0 TILEOPS_MHC_SIMD_PRE_REDUCE=0
            export FGW_MHC_TIMING_PREFIX="${FGW_MHC_TIMING_PREFIX:-tileops-${requested_mode#validate-}-card$card-$(date +%Y%m%d-%H%M%S)-$$}"
        elif [[ "$requested_mode" == validate-native-manifest ]]; then
            export FGW_MHC_VLLM_SWEEP_WINDOWS=1
        fi
        export FGW_MHC_TIMING_PREFIX="${FGW_MHC_TIMING_PREFIX:-tileops-native-card$card-$(date +%Y%m%d-%H%M%S)-$$}"
        printf 'TileOPs native validation with Pre runner, Post runner and result checker enabled\n'
        exec bash "${BASH_SOURCE[0]}" "$card" validate-eager-manifest
        ;;
    validate-result-check-ab)
        repo="${FGW_MHC_TILEOPS_REPO:-../TileOPs-mhc-output-check}"
        if ! git -C "$repo" grep -q TILEOPS_MHC_NATIVE_RESULT_CHECK HEAD -- \
            src/tileops/_ops/_signature_codegen.py; then
            printf 'TileOPs checkout lacks the native mHC result checker: %s\n' "$repo" >&2
            exit 2
        fi
        label="${FGW_MHC_TIMING_PREFIX:-tileops-result-check-card$card-$(date +%Y%m%d-%H%M%S)-$$}"
        for enabled in 0 1; do
            printf 'TileOPs native result checker=%s\n' "$enabled"
            TILEOPS_MHC_NATIVE_RESULT_CHECK="$enabled" FGW_MHC_VLLM_SWEEP_WINDOWS=1 \
                FGW_MHC_TIMING_PREFIX="$label-check$enabled" \
                bash "${BASH_SOURCE[0]}" "$card" validate-allocator-manifest
        done
        exit 0
        ;;
    validate-eager-manifest|validate-allocator-manifest)
        repo="${FGW_MHC_TILEOPS_REPO:-../TileOPs-mhc-output-check}"
        revision="$(git -C "$repo" rev-parse HEAD)"
        allocator=0
        if [[ "$requested_mode" == validate-allocator-manifest ]]; then
            if ! git -C "$repo" grep -q TILEOPS_MHC_CPP_PRE_ALLOCATOR HEAD -- \
                src/tileops/_kernels/ascend/sequence_modeling/mhc_pre.py; then
                printf 'TileOPs checkout lacks the native Pre allocator: %s\n' "$repo" >&2
                exit 2
            fi
            allocator=1
        fi
        printf 'TileOPs eager validation: %s at %s, C++ Pre allocator=%s\n' "$repo" "$revision" "$allocator"
        export FGW_MHC_TILEOPS_REPO="$repo"
        export FGW_MHC_MANIFEST_LOCAL_ONLY=0
        export FGW_MHC_MANIFEST_PROJECTION=cube_full
        export TILEOPS_MHC_NATIVE_STORAGE_CHECK=1
        export TILEOPS_MHC_POST_NATIVE_STORAGE_CHECK=1
        export TILEOPS_MHC_NATIVE_OBSERVER=1
        export TILEOPS_MHC_BOUND_EAGER=1
        export TILEOPS_MHC_CPP_PRE_ALLOCATOR="$allocator"
        exec bash "${BASH_SOURCE[0]}" "$card" validate-manifest
        ;;
    validate-manifest)
        modes=(1 2 3 4)
        projection="${FGW_MHC_MANIFEST_PROJECTION:-cube_full}"
        label="${FGW_MHC_TIMING_PREFIX:-tileops-manifest-card$card-$(date +%Y%m%d-%H%M%S)-$$}"
        ;;
    validate-b4) modes=(1 2 3 4); projection=cube_full; label="tileops-spec-validate-b4-card$card-$(date +%Y%m%d-%H%M%S)-$$" ;;
    allocator-ab-b4) modes=(sweep); projection=cube_full; label=tileops-spec-allocator-ab-b4 ;;
    allocate-b4) modes=(sweep); projection=cube_full; label=tileops-spec-allocate-b4 ;;
    direct-b4) modes=(sweep); projection=cube_full; label=tileops-spec-direct-b4 ;;
    compare-b4) modes=(sweep); projection=cube_full; label=tileops-spec-compare-b4 ;;
    large-pair) modes=(large-full large-m-only); projection=cube_full; label=tileops-spec ;;
    large-stages) modes=(large-stages); projection=cube_m_only; label=tileops-spec ;;
    large-k512-pair) modes=(large-k512-pair); projection=cube_m_only_k512; label=tileops-spec ;;
    large-k512-stages) modes=(large-k512-stages); projection=cube_m_only_k512; label=tileops-spec ;;
    large-k512-deferred-pair) modes=(large-k512-deferred-pair); projection=cube_m_only_k512_deferred; label=tileops-spec ;;
    large-k512-s2) modes=(large-k512-s2-pair large-k512-s2-stages); projection=cube_m_only_k512_deferred_s2; label=tileops-spec ;;
    large-k512-batched) modes=(large-k512-batched-pair large-k512-batched-stages); projection=cube_m_only_k512_batched; label=tileops-spec ;;
    profile-n4096) modes=(large-k512-profile); projection=cube_m_only_k512_batched; label=tileops-spec ;;
    tiling-large) modes=(tiling); label=tileops-spec ;;
    large-k512-post-double) modes=(large-k512-post-double); projection=cube_m_only_k512_batched; label=tileops-spec ;;
    profile-n4096-post-double) modes=(large-k512-post-double-profile); projection=cube_m_only_k512_batched; label=tileops-spec ;;
    *) echo "Usage: $0 [card] [all|tuned-pair|profile-b4|sweep-b4|vllm-scheduler-b4|vllm-sweep-windows|tileops-dispatch-b4|tileops-dispatch-manifest|compare-b4|direct-b4|allocate-b4|allocator-ab-b4|validate-b4|validate-manifest|validate-eager-manifest|validate-allocator-manifest|validate-result-check-ab|validate-native-manifest|validate-native-baseline|validate-padding-b4|validate-valid-row-stores-b4|validate-hoisted-weights-b4|post-runner-ab-b2|pre-runner-ab-b2|simd-pre-ab-b2|k512-pre-ab-b4|padding-pre-ab-b4|large-pair|large-stages|large-k512-pair|large-k512-stages|large-k512-deferred-pair|large-k512-s2|large-k512-batched|profile-n4096|tiling-large|large-k512-post-double|profile-n4096-post-double] [rounds for vllm-sweep-windows]" >&2; exit 2 ;;
esac
export ASCEND_RT_VISIBLE_DEVICES="$card"
devices=(--device /dev/davinci_manager)
for node in /dev/davinci[0-9]* /dev/hisi_hdc /dev/ummu /dev/uburma; do
    if [[ -c "$node" ]]; then
        devices+=(--device "$node")
    fi
done

vllm_only=false
if [[ "$requested_mode" == vllm-scheduler-b4 || "$requested_mode" == vllm-sweep-windows ]]; then
    vllm_only=true
fi
validate=false
if [[ "$requested_mode" == validate-b4 || "$requested_mode" == validate-manifest ]]; then
    validate=true
fi
local_only=false
if [[ "$requested_mode" == validate-manifest && "${FGW_MHC_MANIFEST_LOCAL_ONLY:-0}" == 1 ]]; then
    local_only=true
fi
validation_csvs=()
for mode in "${modes[@]}"; do
    if [[ "$validate" == true || "$requested_mode" == vllm-sweep-windows ]]; then
        round="$mode"
        mode=sweep
    fi
    stage_args=()
    if [[ "$mode" == stages || "$mode" == large-*-stages || "$mode" == large-stages ]]; then
        stage_args=(--split-stages)
    fi
    prefix="$label-$mode-card$card"
    if [[ "$validate" == true || "$requested_mode" == vllm-sweep-windows ]]; then
        prefix="$label-round$round"
        if [[ "$validate" == true ]]; then
            validation_csvs+=("$prefix-tilelang.csv" "$prefix-vllm.csv")
        fi
    fi
    common=(--tileops-spec --device npu:0 "${stage_args[@]}")
    if [[ "$mode" == sweep ]]; then
        common+=(--sweep-pairs 1 8 32)
        if [[ "${FGW_MHC_COMPARE_PADDING_B4:-0}" == 1 || ( "$requested_mode" != validate-manifest && "$requested_mode" != tileops-dispatch-manifest && "$requested_mode" != vllm-sweep-windows ) ]]; then
            common+=(--batch 4)
        fi
    fi
    if [[ "$requested_mode" == vllm-scheduler-b4 ]]; then
        export FGW_MHC_VLLM_SCHEDULER=1
        common=(--tileops-spec --device npu:0 --batch 4 --sweep-pairs 32)
    fi
    merge_args=()
    baseline="$prefix-vllm.csv"
    if [[ "$mode" == large-k512-* ]]; then
        common+=(--large-k512-cases --pairs-per-event 8)
        merge_args+=(--large-k512-cases)
    elif [[ "$mode" == large-* ]]; then
        common+=(--large-tokens)
        merge_args+=(--large-tokens)
        if [[ "$mode" == large-m-only ]]; then
            baseline="$label-large-full-card$card-vllm.csv"
            projection=cube_m_only
        fi
    fi
    tilelang_args=()
    if [[ "$requested_mode" == tileops-dispatch-manifest ]]; then
        tilelang_args+=(--verify-mhc-stream --compare-tileops-dispatch --tileops-host-profile "$prefix-host")
    fi
    if [[ "${2:-all}" == tileops-dispatch-b4 ]]; then
        tilelang_args+=(--verify-b4-stream --compare-tileops-dispatch)
    fi
    if [[ "${2:-all}" == allocator-ab-b4 ]]; then
        tilelang_args+=(--allocator-ab-b4)
    fi
    if [[ "$validate" == true ]]; then
        tilelang_args+=(--verify-b4-stream)
        if [[ "${FGW_MHC_COMPARE_PADDING_B4:-0}" == 1 ]]; then
            tilelang_args+=(--padding-sweep-b4)
        fi
    fi
    if [[ "${2:-all}" == compare-b4 || "${2:-all}" == direct-b4 || "${2:-all}" == allocate-b4 ]]; then
        tilelang_args+=(--compare-fresh-b4)
        if [[ "${2:-all}" == direct-b4 || "${2:-all}" == allocate-b4 ]]; then
            tilelang_args+=(--compare-direct-b4)
        fi
        if [[ "${2:-all}" == allocate-b4 ]]; then
            tilelang_args+=(--compare-allocate-b4)
        fi
    fi
    if [[ "$mode" == large-k512-post-double || "$mode" == large-k512-post-double-profile ]]; then
        common+=(--n4096-only)
        merge_args+=(--n4096-only)
        tilelang_args+=(--full-h-double-post)
    fi
    tilelang_output=(--output "$prefix-tilelang.csv")
    vllm_output=(--output "$prefix-vllm.csv")
    if [[ "$mode" == profile || "$mode" == large-k512-*-profile || "$mode" == large-k512-profile ]]; then
        profile_batch=4
        if [[ "$mode" == profile ]]; then
            common+=(--pairs-per-event 32 --profile-steps 32)
        fi
        if [[ "$mode" == large-k512* ]]; then
            profile_batch=4096
        fi
        profile_dir="$prefix-b$profile_batch-$(date +%Y%m%d-%H%M%S)-$$"
        common+=(--profile-batch "$profile_batch" --profile-dir "$profile_dir")
        tilelang_output=()
        vllm_output=()
    fi
    run_tilelang() {
        python bench_vllm_ascend.py --backend tilelang --projection "$projection" \
            "${common[@]}" "${tilelang_args[@]}" "${tilelang_output[@]}"
    }
    vllm_first=false
    if [[ "$validate" == true ]] && [[ "$local_only" == false ]] && (( round % 2 == 0 )); then
        vllm_first=true
    fi
    if [[ "$mode" != tiling && "$vllm_first" == false && "$vllm_only" == false ]]; then
        run_tilelang
    fi
    if [[ "$mode" != large-m-only && "$local_only" == false ]]; then
        cann_env=()
        vllm_args=("${common[@]}" "${vllm_output[@]}")
        if [[ "$mode" == tiling ]]; then
            cann_env=(-e ASCEND_GLOBAL_LOG_LEVEL=1 -e ASCEND_SLOG_PRINT_TO_STDOUT=1)
            vllm_args=("${common[@]}" --large-k512-cases --tiling-only)
        fi

        run_vllm() {
            docker run --rm --pull=never --shm-size=1g "${devices[@]}" \
                "${cann_env[@]}" -e ASCEND_RT_VISIBLE_DEVICES -e FGW_MHC_VLLM_TIMING_DIAGNOSTICS \
                -e FGW_MHC_VLLM_TIMELINE -e FGW_MHC_VLLM_SCHEDULER -e FGW_MHC_VLLM_SWEEP_WINDOWS \
                -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
                -v /usr/local/dcmi:/usr/local/dcmi:ro \
                -v "$(command -v npu-smi):/usr/local/bin/npu-smi:ro" \
                -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
                -v "$PWD:/fgw-mhc" -w /fgw-mhc --entrypoint python \
                quay.io/ascend/vllm-ascend:v0.30.0-a5 bench_vllm_ascend.py \
                --backend vllm "${vllm_args[@]}"
        }

        if [[ "$mode" == tiling ]]; then
            log="$prefix-$(date +%Y%m%d-%H%M%S).log"
            if ! run_vllm >"$log" 2>&1; then
                tail -n 60 "$log" >&2
                exit 1
            fi
            grep -E 'BEGIN vLLM HcPre|END vLLM HcPre|HcPre arch35 tiling decision' "$log" || true
            if ! grep -q 'HcPre arch35 tiling decision' "$log"; then
                echo "The runtime did not emit the HcPre tiling decision to stdout."
            fi
            echo "Full CANN log: $log"
            continue
        fi
        run_vllm
    fi
    if [[ "$vllm_only" == true ]]; then
        continue
    fi
    if [[ "$vllm_first" == true ]]; then
        run_tilelang
    fi
    if [[ "$mode" == profile || "$mode" == large-k512-*-profile || "$mode" == large-k512-profile ]]; then
        cat "$profile_dir"/{tilelang,vllm}/"b$profile_batch-h2560"/unprofiled-pair.csv
        if [[ "$mode" == profile ]]; then
            cat "$profile_dir"/{tilelang,vllm}/"b$profile_batch-h2560"/device-pair.csv
        fi
        continue
    fi
    if [[ "$mode" == sweep ]]; then
        if [[ "$local_only" == true ]]; then
            cat "$prefix-tilelang.csv"
            continue
        fi
        cat "$prefix-tilelang.csv" "$prefix-vllm.csv"
        if [[ "$requested_mode" == tileops-dispatch-manifest ]]; then
            python - "$prefix-tilelang.csv" "$prefix-vllm.csv" <<'PY'
import csv
import sys
from statistics import mean

def load(path):
    with open(path, newline="") as source:
        return {(r["batch"], r["hidden"], int(r["pairs_per_event"]), r["projection"], r["order"]):
                float(r["pair_us"]) for r in csv.DictReader(source)}

fgw, vllm = map(load, sys.argv[1:])
for b, h, count in sorted({key[:3] for key in fgw}):
    def latency(rows, name):
        return mean(rows[b, h, count, name, order] for order in ("forward", "reverse"))

    public = latency(fgw, "tileops_public")
    kernel = latency(fgw, "tileops_kernel")
    baseline = latency(vllm, "")
    print(f"B={b} H={h}, {count} pairs/event: public {public:.3f} us, "
          f"kernel {kernel:.3f} us, gap {public - kernel:.3f} us, "
          f"vLLM {baseline:.3f} us, public speedup {baseline / public:.3f}x")
PY
        fi
        if [[ "${2:-all}" == allocator-ab-b4 ]]; then
            python - "$prefix-tilelang.csv" "$prefix-vllm.csv" <<'PY'
import csv
from statistics import mean, median
import sys

def read(path):
    with open(path, newline="") as source:
        return {(int(row["pairs_per_event"]), row["order"], row["projection"]): float(row["pair_us"])
                for row in csv.DictReader(source)}

fgw, vllm = map(read, sys.argv[1:])
for count in (1, 8, 32):
    orders = ("forward", "reverse")
    baseline = mean(vllm[count, order, ""] for order in orders)
    python_us = [fgw[count, f"{cycle}-{order}", "python_pre"] for cycle in range(1, 5) for order in orders]
    cpp_us = [fgw[count, f"{cycle}-{order}", "cpp_pre"] for cycle in range(1, 5) for order in orders]
    deltas = [a - b for a, b in zip(python_us, cpp_us, strict=True)]
    wins = sum(delta > 0 for delta in deltas)
    print(f"{count} pairs/event: Python {median(python_us):.3f} us, C++ {median(cpp_us):.3f} us, "
          f"paired saving {median(deltas):+.3f} us, C++ wins {wins}/{len(deltas)}, "
          f"vLLM {baseline:.3f} us")
PY
        fi
        if [[ "${2:-all}" == compare-b4 || "${2:-all}" == direct-b4 || "${2:-all}" == allocate-b4 || "${2:-all}" == tileops-dispatch-b4 ]]; then
            python - "$prefix-tilelang.csv" "$prefix-vllm.csv" <<'PY'
import csv
from statistics import mean
import sys

def times(path):
    with open(path, newline="") as source:
        return {(row["projection"], row["order"]): float(row["pair_us"])
                for row in csv.DictReader(source) if row["pairs_per_event"] == "32"}

fgw, vllm = map(times, sys.argv[1:])
orders = ("forward", "reverse")
baseline = mean(vllm["", order] for order in orders)
for name in dict.fromkeys(name for name, _ in fgw):
    latency = mean(fgw[name, order] for order in orders)
    print(f"{name}: {latency:.3f} us/pair, vLLM {baseline:.3f} us/pair, {baseline / latency:.3f}x")
if ("tileops_kernel", "forward") in fgw:
    delta = mean(fgw["tileops_public", order] - fgw["tileops_kernel", order] for order in orders)
    print(f"TileOPs public-to-kernel gap: {delta:.3f} us/pair at 32 pairs/event")
if ("cube_full_fresh_direct", "forward") in fgw:
    saved = mean(fgw["cube_full_fresh", order] - fgw["cube_full_fresh_direct", order] for order in orders)
    print(f"Direct launcher delta: {saved:+.3f} us/pair saved at 32 pairs/event")
if ("cube_full_fresh_direct_cpp", "forward") in fgw:
    saved = mean(fgw["cube_full_fresh_direct", order] - fgw["cube_full_fresh_direct_cpp", order] for order in orders)
    print(f"C++ allocator delta: {saved:+.3f} us/pair saved at 32 pairs/event")
PY
        fi
        continue
    fi
    python bench_vllm_ascend.py --merge "$prefix-tilelang.csv" "$baseline" \
        "${merge_args[@]}" --output "$prefix-results.csv"
    cat "$prefix-results.csv"
done

if [[ "$validate" == true && "$local_only" == false ]]; then
    python - "${validation_csvs[@]}" <<'PY'
import csv
import os
from statistics import mean, median
import sys

def latencies(path, *, variants=False):
    groups = {}
    with open(path, newline="") as source:
        for row in csv.DictReader(source):
            key = (int(row["batch"]), int(row["hidden"]), int(row["pairs_per_event"]), row["order"])
            groups.setdefault(row["projection"] if variants else "", {})[key] = float(row["pair_us"])
    return groups

compare_padding = os.getenv("FGW_MHC_COMPARE_PADDING_B4") == "1"
variant = "skip_padding"
if os.getenv("FGW_MHC_COMPARE_VALID_ROW_STORES") == "1":
    variant = "valid_row_stores"
elif os.getenv("FGW_MHC_COMPARE_HOISTED_WEIGHTS") == "1":
    variant = "hoisted_weights"
orders = ("forward", "reverse")
ratios = {}
paths = iter(sys.argv[1:])
for round_id, (fgw_path, vllm_path) in enumerate(zip(paths, paths, strict=True), start=1):
    candidates = latencies(fgw_path, variants=compare_padding)
    (vllm,) = latencies(vllm_path).values()
    if compare_padding and candidates.keys() != {"baseline", variant}:
        raise ValueError(f"Round {round_id} is missing a B4 variant")
    for projection, fgw in candidates.items():
        if not fgw or fgw.keys() != vllm.keys():
            raise ValueError(f"Round {round_id} has mismatched B/H cases or event sizes")
        label = f" {projection}" if len(candidates) > 1 else ""
        for batch, hidden, count in sorted({key[:3] for key in fgw}):
            ours = mean(fgw[batch, hidden, count, order] for order in orders)
            baseline = mean(vllm[batch, hidden, count, order] for order in orders)
            ratio = baseline / ours
            ratios.setdefault((batch, hidden, count, label), []).append(ratio)
            print(f"Round {round_id}, B={batch} H={hidden}, {count} pairs/event:{label} "
                  f"candidate {ours:.3f} us, vLLM {baseline:.3f} us, {ratio:.3f}x")

for (batch, hidden, count, label), samples in ratios.items():
    wins = sum(value > 1 for value in samples)
    print(f"B={batch} H={hidden}, {count} pairs/event:{label} median {median(samples):.3f}x, "
          f"range {min(samples):.3f} to {max(samples):.3f}x, wins {wins}/{len(samples)}")
PY
fi
