"""Compare native FGW-mHC and vLLM AscendC Pre + Post pipelines on one NPU."""

import argparse
import csv
from contextlib import nullcontext
import math
import os
import sys
from importlib.util import find_spec
from pathlib import Path
from statistics import median
from threading import get_native_id
from time import perf_counter_ns

from bench_mhc import CASES, time_us


LARGE_TOKEN_CASES = ((256, 2560), (1024, 2560), (4096, 2560))


def thread_snapshot():
    snapshots = {}
    for task in Path("/proc/self/task").iterdir():
        try:
            stat = (task / "stat").read_text()
            name, fields = stat[stat.index("(") + 1:].rsplit(")", 1)
            runtime, wait, slices = map(int, (task / "schedstat").read_text().split()[:3])
        except (FileNotFoundError, ProcessLookupError):
            continue
        snapshots[int(task.name)] = (name, int(fields.split()[36]), runtime, wait, slices)
    return snapshots


def diagnose_vllm_scheduler(submit, torch, repeat, path):
    caller = get_native_id()
    schedstats = Path("/proc/sys/kernel/sched_schedstats")
    wait_enabled = schedstats.read_text().strip() if schedstats.exists() else "unknown"
    samples = []
    for window in range(1, repeat + 1):
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        before = thread_snapshot()
        begin = perf_counter_ns()
        start.record()
        result = submit()
        end.record()
        queued = perf_counter_ns()
        end.synchronize()
        finished = perf_counter_ns()
        after = thread_snapshot()
        samples.append((window, start.elapsed_time(end) * 1000, (queued - begin) / 1000,
                        (finished - begin) / 1000, before, after))
        del result

    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(("window", "pairs", "event_us", "enqueue_us", "wall_us", "tid", "thread",
                         "caller", "cpu_before", "cpu_after", "cpu_run_us", "cpu_wait_us",
                         "cpu_slices", "schedstats_enabled"))
        for window, event, enqueue, wall, before, after in samples:
            for tid in sorted(before.keys() & after.keys()):
                name, cpu, runtime, wait, slices = before[tid]
                _, next_cpu, next_runtime, next_wait, next_slices = after[tid]
                if tid != caller and (runtime, wait, slices) == (next_runtime, next_wait, next_slices):
                    continue
                writer.writerow((window, 32, f"{event:.3f}", f"{enqueue:.3f}", f"{wall:.3f}",
                                 tid, name, int(tid == caller), cpu, next_cpu,
                                 f"{(next_runtime - runtime) / 1000:.3f}",
                                 f"{(next_wait - wait) / 1000:.3f}", next_slices - slices, wait_enabled))
    rates = [event / 32 for _, event, *_ in samples]
    print(f"vLLM scheduler diagnostic: {len(rates)} windows, median {median(rates):.3f}, "
          f"range {min(rates):.3f} to {max(rates):.3f} us/pair; schedstats={wait_enabled}; CSV {path}",
          flush=True)


def measure_runner_ab(torch, variants, pre_inputs, layer_out, repeat, warmup, writer, batch, hidden):
    reference_pre, _ = next(iter(variants.values()))
    residual, _, weights = reference_pre(*pre_inputs)
    for pre, post in variants.values():
        for _ in range(warmup):
            residual_now, _, weights_now = pre(*pre_inputs)
            post(layer_out, weights_now, residual_now)
    torch.npu.synchronize()

    def pair(pre, post):
        residual_now, layer, weights_now = pre(*pre_inputs)
        return layer, post(layer_out, weights_now, residual_now)

    for stage in ("pair", "pre", "post"):
        samples = {name: [] for name in variants}
        for index in range(repeat):
            order = tuple(variants)
            if index % 2:
                order = order[::-1]
            for position, name in enumerate(order, 1):
                pre, post = variants[name]
                if stage == "pair":
                    def submit():
                        return pair(pre, post)
                elif stage == "pre":
                    def submit():
                        return pre(*pre_inputs)
                else:
                    def submit():
                        return post(layer_out, weights, residual)
                telemetry = []
                time_us(submit, torch, 0, 1, telemetry=telemetry)
                (sample,) = telemetry
                samples[name].append(sample)
                writer.writerow((stage, index + 1, position, name, *sample))
        for name, rows in samples.items():
            event, host, wall, cpu, _ = map(median, zip(*rows, strict=True))
            print(f"B={batch} H={hidden} {stage} {name}: event={event:.3f}, submit={host:.3f}, "
                  f"wall={wall:.3f}, submit_cpu={cpu:.3f} us", flush=True)


def merge_results(tilelang_path, vllm_path, output_path, cases=CASES):
    tables = []
    projections = {}
    for path, backend in ((tilelang_path, "tilelang"), (vllm_path, "vllm")):
        with path.open(newline="", encoding="utf-8") as source:
            rows = list(csv.DictReader(source))
        stages = {row.get("stage", "pair") for row in rows}
        if stages not in ({"pair"}, {"pre", "post"}):
            raise ValueError(f"{path} must contain either pair timings or separate pre and post timings")
        if len(rows) != len(cases) * len(stages) or any(row["backend"] != backend for row in rows):
            raise ValueError(f"{path} must contain all requested cases for {backend}")
        table = {}
        for row in rows:
            stage = row.get("stage", "pair")
            latency = float(row["pair_us"] if stage == "pair" else row["stage_us"])
            if not math.isfinite(latency) or latency <= 0:
                raise ValueError(f"Invalid median latency in {path}: {row}")
            key = tuple(int(row[field]) for field in ("batch", "hidden", "sinkhorn_iters", "warmup", "repeat"))
            key = (*key, float(row.get("sinkhorn_eps", 1e-6)), int(row.get("pairs_per_event", 1)), stage)
            table[key] = latency
            if backend == "tilelang":
                route = row.get("projection", "vector")
                projections[key] = "cube_split" if route == "cube" else route
        if sorted((key[:2], key[-1]) for key in table) != sorted((shape, stage) for shape in cases for stage in stages):
            raise ValueError(f"{path} does not contain the requested benchmark shapes")
        tables.append(table)

    tilelang, vllm = tables
    if tilelang.keys() != vllm.keys():
        raise ValueError("Benchmark stages, shapes, Sinkhorn parameters, warmup and repetitions must match")
    with output_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        split = any(key[-1] != "pair" for key in tilelang)
        show_count = any(key[-2] != 1 for key in tilelang)
        count_columns = (("calls_per_event" if split else "pairs_per_event"),) if show_count else ()
        stage_columns = ("stage",) if split else ()
        metric = "stage" if split else "pair"
        writer.writerow(("batch", "hidden", "sinkhorn_iters", "warmup", "repeat", "sinkhorn_eps", *count_columns, *stage_columns,
                         "tilelang_projection", f"tilelang_{metric}_us", f"vllm_ascendc_{metric}_us",
                         "vllm_over_tilelang_speedup"))
        for key, latency in tilelang.items():
            fields = (*key[:-2], *((key[-2],) if show_count else ()), *((key[-1],) if split else ()))
            writer.writerow((*fields, projections[key], f"{latency:.3f}", f"{vllm[key]:.3f}", f"{vllm[key] / latency:.3f}"))


def prepare_vllm_opp():
    """Expose packaged OPP metadata before torch_npu initializes CANN."""
    spec = find_spec("vllm_ascend")
    if spec is None or spec.origin is None:
        raise ImportError("vllm_ascend is not installed")
    vendors = Path(spec.origin).parent / "_cann_ops_custom" / "vendors"
    paths = sorted(str(path) for path in vendors.glob("*") if path.is_dir())
    existing = os.environ.get("ASCEND_CUSTOM_OPP_PATH", "").split(os.pathsep)
    os.environ["ASCEND_CUSTOM_OPP_PATH"] = os.pathsep.join(
        dict.fromkeys(path for path in (*paths, *existing) if path)
    )


def summarize_profile(directory, backend, steps, *, routes=()):
    """Report device durations and gaps for consecutive native Pre/Post launches."""
    reports = list(directory.rglob("kernel_details.csv"))
    if not reports:
        print(f"No kernel_details.csv under {directory}", flush=True)
        return
    report = max(reports, key=lambda path: path.stat().st_mtime_ns)
    events = []
    with report.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        columns = {name.strip().lower().replace(" ", ""): name for name in reader.fieldnames or ()}
        required = ("name", "starttime(us)", "duration(us)")
        if any(name not in columns for name in required):
            print(f"{report}: unexpected profiler columns {reader.fieldnames}", flush=True)
            return
        name_col, start_col, duration_col = (columns[name] for name in required)
        for row in reader:
            name = row[name_col].lower()
            if (any(kernel in name for kernel in ("project_cube_fused", "project_cube_m_only")) if backend == "tilelang" else "hcpre" in name):
                stage = "pre"
            elif ("post" in name if backend == "tilelang" else "hcpost" in name):
                stage = "post"
            else:
                continue
            events.append((float(row[start_col]), float(row[duration_col]), stage, row[name_col]))
    events.sort(key=lambda event: event[0])
    if [event[2] for event in events] != ["pre", "post"] * steps:
        print(f"{report}: expected {steps} alternating Pre/Post pairs, matched "
              f"{[(event[2], event[3]) for event in events]}", flush=True)
        return
    pairs = list(zip(events[::2], events[1::2]))
    if not routes:
        write_device_summary(directory, backend, pairs)
        return
    if len(routes) != len(pairs):
        raise ValueError("Profile route labels must match the number of captured pairs")
    for route in dict.fromkeys(routes):
        route_dir = directory / route
        route_dir.mkdir(exist_ok=True)
        selected = [pair for name, pair in zip(routes, pairs, strict=True) if name == route]
        write_device_summary(route_dir, route, selected, measure_between=False)


def write_device_summary(directory, label, pairs, *, measure_between=True):
    # Across-route intervals are excluded when the capture interleaves paths.
    steps = len(pairs)
    totals = (
        median(pre[1] for pre, post in pairs),
        median(post[1] for pre, post in pairs),
        median(post[0] - (pre[0] + pre[1]) for pre, post in pairs),
        median(post[0] + post[1] - pre[0] for pre, post in pairs),
    )
    between_pairs = [
        next_pre[0] - (post[0] + post[1])
        for (_, post), (next_pre, _) in zip(pairs, pairs[1:])
        if measure_between
    ]
    with (directory / "device-pair.csv").open("w", newline="", encoding="utf-8") as target:
        writer = csv.writer(target)
        writer.writerow(("backend", "pairs", "pre_us", "post_us", "pre_to_post_gap_us",
                         "pair_span_us", "post_to_next_pre_gap_us"))
        writer.writerow((label, steps, *(f"{value:.6f}" for value in totals),
                         f"{median(between_pairs):.6f}" if between_pairs else ""))
    gap_suffix = f", post_to_next_pre_gap={median(between_pairs):.3f} us" if between_pairs else ""
    print(f"{label} device medians across {steps} profiled pairs: pre={totals[0]:.3f} us, "
          f"post={totals[1]:.3f} us, pre_to_post_gap={totals[2]:.3f} us, "
          f"pair_span={totals[3]:.3f} us{gap_suffix}", flush=True)


def profile_pair(pair, torch, profiler, directory, warmup, steps, *, profile_step=None):
    for _ in range(warmup):
        pair()
    torch.npu.synchronize()

    directory.mkdir(parents=True, exist_ok=True)
    with profiler.profile(
        activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
        schedule=profiler.schedule(wait=0, warmup=0, active=steps, repeat=1),
        on_trace_ready=profiler.tensorboard_trace_handler(str(directory)),
        record_shapes=False,
        profile_memory=False,
        with_stack=False,
    ) as capture:
        for step in range(steps):
            with torch.profiler.record_function(f"mhc_pair_{step:02d}"):
                if profile_step is None:
                    pair(trace=True)
                else:
                    profile_step(step)
            if step == steps - 1:
                torch.npu.synchronize()
            capture.step()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--repeat", type=int, default=100)
    parser.add_argument("--projection", choices=("vector", "cube_split", "cube", "cube_mk", "cube_full", "cube_full_simd", "cube_full_tail", "cube_full_k", "cube_m_only", "cube_m_only_k512", "cube_m_only_k512_deferred", "cube_m_only_k512_deferred_s2", "cube_m_only_k512_batched", "tileops_tuned"), default="cube")
    parser.add_argument("--sinkhorn-iters", type=int, default=20)
    parser.add_argument("--output", type=Path, default=Path("vllm-ascend-results.csv"))
    parser.add_argument("--sweep-pairs", type=int, nargs="+", metavar="PAIRS",
                        help="Test whole-pair latency with several pair counts per NPU event")
    parser.add_argument("--batch", type=int, choices=[batch for batch, _ in CASES],
                        help="Limit the event batch-size sweep to one workload")
    parser.add_argument("--compare-fresh-b4", action="store_true",
                        help="Interleave the regular and fresh-output B4 TileLang paths in the sweep")
    parser.add_argument("--tileops-host-profile", type=Path,
                        help="Write per-stage CPU profiles after the dispatch latency sweep")
    parser.add_argument("--compare-tileops-dispatch", action="store_true",
                        help="Compare TileOPs public calls with its already-selected kernels")
    parser.add_argument("--verify-b4-stream", "--verify-mhc-stream", dest="verify_b4_stream", action="store_true",
                        help="Check the normal B4 calls on a non-default NPU stream before timing")
    parser.add_argument("--allocator-ab-b4", action="store_true",
                        help="Interleave Python and C++ allocation at the normal B4 entry points")
    parser.add_argument("--compare-allocate-b4", action="store_true",
                        help="A/B test C++ batch allocation with exported launchers")
    parser.add_argument("--compare-direct-b4", action="store_true",
                        help="Include fresh outputs with the exported TileLang launchers")
    parser.add_argument("--split-stages", action="store_true", help="Measure each backend’s native Pre and Post separately")
    parser.add_argument("--profile-dir", type=Path, help="Capture consecutive pair launches with the NPU profiler")
    parser.add_argument("--profile-batch", type=int)
    parser.add_argument("--profile-steps", type=int, default=12)
    parser.add_argument("--large-tokens", action="store_true", help="Measure 256, 1024, and 4096 tokens at H=2560")
    parser.add_argument("--n4096-only", action="store_true", help="Limit K512 cases to N=4096")
    parser.add_argument("--full-h-double-post", action="store_true", help="Use the full H tile with double buffering for TileLang Post")
    parser.add_argument("--large-k512-cases", action="store_true", help="Use the 1024 and 4096 token K512 workloads")
    parser.add_argument("--pairs-per-event", type=int, default=1)
    parser.add_argument("--tiling-only", action="store_true", help="Launch vLLM Pre once per case for CANN logging")
    parser.add_argument("--list-cases", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--backend", choices=("both", "tilelang", "vllm"), default="both")
    mode.add_argument("--merge", type=Path, nargs=2, metavar=("TILELANG_CSV", "VLLM_CSV"))
    parser.add_argument("--tileops-spec", action="store_true", help="Use TileOPs mHC manifest Sinkhorn settings")
    parser.add_argument("--post-runner-ab-b2", dest="runner_ab_b2", action="store_const", const="post",
                        help="Alternate two TileOPs public Post paths in one B2 process")
    parser.add_argument("--pre-runner-ab-b2", dest="runner_ab_b2", action="store_const", const="pre",
                        help="Alternate two TileOPs public Pre paths in one B2 process")
    parser.add_argument("--simd-pre-ab-b2", dest="runner_ab_b2", action="store_const", const="simd",
                        help="Compare SIMT and SIMD TileOPs Pre reduction in one B2 process")
    parser.add_argument("--k512-pre-ab-b4", dest="runner_ab_b2", action="store_const", const="k512",
                        help="Compare 256 and 512 wide TileOPs Pre splits in one B4 process")
    parser.add_argument("--padding-pre-ab-b4", dest="runner_ab_b2", action="store_const", const="padding",
                        help="Compare normal and reduced padded-row work in B4 Pre")
    parser.add_argument("--padding-sweep-b4", dest="runner_ab_b2", action="store_const", const="padding_sweep",
                        help="Sweep both B4 public Pre padding variants")
    args = parser.parse_args()
    if args.tiling_only and (args.backend != "vllm" or args.merge or args.profile_dir
                             or args.split_stages or args.sweep_pairs):
        parser.error("--tiling-only requires --backend vllm without timing modes")
    if args.n4096_only and not args.large_k512_cases:
        parser.error("--n4096-only requires --large-k512-cases")
    if args.full_h_double_post and (not args.n4096_only or args.backend != "tilelang"):
        parser.error("--full-h-double-post requires --n4096-only and --backend tilelang")
    if args.large_k512_cases:
        args.large_tokens = True
        cases = LARGE_TOKEN_CASES[-1:] if args.n4096_only else LARGE_TOKEN_CASES[1:]
    else:
        cases = LARGE_TOKEN_CASES if args.large_tokens else CASES
    if args.pairs_per_event < 1 or (args.pairs_per_event > 1 and (
        args.merge or args.backend == "both" or args.sweep_pairs
    )):
        parser.error("--pairs-per-event must be positive and requires single-backend timing when greater than 1")
    if args.profile_batch is not None and (not args.profile_dir or args.profile_batch not in dict(cases)):
        parser.error("--profile-batch requires --profile-dir and a batch in the selected benchmark cases")
    if args.large_tokens and args.batch is not None:
        parser.error("--large-tokens cannot be used with the small-case batch filters")
    if args.tileops_spec:
        if args.merge or args.backend == "both":
            parser.error("--tileops-spec requires a single backend")
        args.sinkhorn_iters = 1
    if args.profile_dir and (args.merge or args.split_stages or args.backend == "both"):
        parser.error("--profile-dir requires one backend and continuous pair execution")
    if args.sweep_pairs is not None and (
        args.merge or args.split_stages or args.profile_dir or args.backend == "both"
    ):
        parser.error("--sweep-pairs requires a single backend and unprofiled pair execution")
    if args.sweep_pairs is not None and min(args.sweep_pairs) < 1:
        parser.error("pair counts must be positive")
    if args.verify_b4_stream and (
        args.backend != "tilelang" or args.batch not in (None, 1, 2, 4) or not args.sweep_pairs
        or args.projection not in ("cube_full", "tileops_tuned") or args.full_h_double_post
    ):
        parser.error("--verify-mhc-stream requires a TileLang manifest sweep with default Post")
    if args.allocator_ab_b4 and (
        args.backend != "tilelang" or args.batch != 4 or not args.sweep_pairs
        or args.projection != "cube_full" or args.compare_fresh_b4 or args.full_h_double_post
    ):
        parser.error("--allocator-ab-b4 requires a B4 TileLang cube_full sweep with default Post")
    if args.compare_allocate_b4 and not args.compare_direct_b4:
        parser.error("--compare-allocate-b4 requires --compare-direct-b4")
    if args.compare_direct_b4 and not args.compare_fresh_b4:
        parser.error("--compare-direct-b4 requires --compare-fresh-b4")
    if args.compare_fresh_b4 and (
        args.backend != "tilelang" or args.batch != 4 or not args.sweep_pairs
        or args.projection != "cube_full" or args.full_h_double_post
    ):
        parser.error("--compare-fresh-b4 requires a B4 TileLang cube_full sweep with default Post")
    if args.batch is not None and args.sweep_pairs is None:
        parser.error("--batch requires --sweep-pairs")
    tileops_repo = os.environ.get("FGW_MHC_TILEOPS_REPO") if args.backend == "tilelang" else None
    padding_sweep = args.runner_ab_b2 == "padding_sweep"
    compare_weights = padding_sweep and os.getenv("FGW_MHC_COMPARE_HOISTED_WEIGHTS") == "1"
    compare_stores = padding_sweep and os.getenv("FGW_MHC_COMPARE_VALID_ROW_STORES") == "1"
    if args.runner_ab_b2 and (
        not tileops_repo or not args.verify_b4_stream or args.batch != (4 if args.runner_ab_b2 in ("k512", "padding", "padding_sweep") else 2)
        or args.sweep_pairs != ([1, 8, 32] if padding_sweep else [1])
        or not args.tileops_spec
    ):
        parser.error("Runner A/B requires TileOPs, --verify-mhc-stream, --tileops-spec, "
                     "the matching --batch and --sweep-pairs")
    if args.tileops_host_profile and not args.compare_tileops_dispatch:
        parser.error("--tileops-host-profile requires --compare-tileops-dispatch")
    if args.compare_tileops_dispatch and not tileops_repo:
        parser.error("--compare-tileops-dispatch requires FGW_MHC_TILEOPS_REPO")
    if tileops_repo and (not args.verify_b4_stream or args.compare_fresh_b4 or args.allocator_ab_b4):
        parser.error("FGW_MHC_TILEOPS_REPO requires a normal mHC validation sweep")
    if args.merge:
        merge_results(*args.merge, args.output, cases=cases)
        return
    if args.split_stages and args.backend == "both":
        parser.error("--split-stages requires --backend tilelang or --backend vllm")
    if args.list_cases:
        for batch, hidden in cases:
            print(f"B={batch} n=4 hidden={hidden}")
        return
    if min(args.warmup, args.repeat, args.sinkhorn_iters, args.profile_steps) < 1:
        parser.error("warmup, repeat, sinkhorn iterations and profile steps must be positive")

    if args.backend != "tilelang":
        try:
            prepare_vllm_opp()
        except ImportError as exc:
            parser.exit(1, f"Could not locate vLLM Ascend custom ops: {exc}\n")

    import torch
    import torch_npu  # noqa: F401

    from fgw_mhc import mhc_post, mhc_pre
    from fgw_mhc.reference import post_reference, pre_reference

    eps = 0.02 if args.tileops_spec else 1e-6
    if tileops_repo:
        source = Path(tileops_repo).resolve() / "src"
        if not (source / "tileops" / "ascend.py").is_file():
            parser.error(f"Missing TileOPs Ascend source under {source}")
        sys.path.insert(0, str(source))
        import tileops.ascend  # noqa: F401
        from tileops.sequence_modeling import MHCPostFwdOp, MHCPreFwdOp

    device = torch.device(args.device)
    if args.backend != "tilelang":
        try:
            from vllm_ascend.utils import bootstrap_custom_op_env

            bootstrap_custom_op_env()
            import vllm_ascend.vllm_ascend_C  # noqa: F401

            vllm_pre = torch.ops._C_ascend.npu_hc_pre_v2
            vllm_post = torch.ops._C_ascend.npu_hc_post
        except (ImportError, OSError, AttributeError) as exc:
            parser.exit(1, f"Could not load vLLM Ascend A5 HcPre/HcPost custom ops: {exc}\n")

    torch.npu.set_device(device)
    rng = torch.Generator().manual_seed(42)
    output_context = nullcontext(sys.stdout) if args.profile_dir or args.tiling_only else args.output.open("w", encoding="utf-8", newline="")
    collect_windows = (
        args.backend == "vllm" and args.sweep_pairs
        and os.getenv("FGW_MHC_VLLM_SWEEP_WINDOWS") == "1"
    )
    window_rows = []
    with output_context as output:
        writer = csv.writer(output)
        if args.profile_dir or args.tiling_only:
            pass
        elif args.runner_ab_b2 and not padding_sweep:
            writer.writerow(("stage", "sample", "position", "variant" if args.runner_ab_b2 in ("simd", "k512", "padding") else f"{args.runner_ab_b2}_runner", "event_us",
                             "host_enqueue_us", "host_wall_us", "caller_enqueue_cpu_us", "caller_wall_cpu_us"))
        elif args.sweep_pairs:
            writer.writerow(("backend", "batch", "hidden", "sinkhorn_iters", "projection",
                             "pairs_per_event", "order", "pair_us"))
        elif args.split_stages:
            writer.writerow(("backend", "batch", "hidden", "sinkhorn_iters", "warmup", "repeat", "projection", "stage", "stage_us", "sinkhorn_eps", "pairs_per_event"))
        elif args.backend != "both":
            writer.writerow(("backend", "batch", "hidden", "sinkhorn_iters", "warmup", "repeat", "projection", "pair_us", "sinkhorn_eps", "pairs_per_event"))
        else:
            writer.writerow((
                "batch", "hidden", "sinkhorn_iters", "tilelang_projection", "tilelang_pair_us", "vllm_ascendc_pair_us",
                "vllm_over_tilelang_speedup", "layer_max_abs_diff", "h_post_max_abs_diff",
                "native_pair_output_max_abs_diff",
            ))
        output.flush()
        for batch, hidden in cases:
            route = args.projection
            if route == "tileops_tuned":
                route = "cube_m_only" if (batch, hidden) in ((1, 1280), (2, 1920)) else "cube_full"
            projection_label = "cube_fused" if route == "cube" else route
            width = 4 * hidden
            x = torch.randn(batch, width, generator=rng).to(device, torch.bfloat16)
            phi = (torch.randn(width, 24, generator=rng) / math.sqrt(width)).to(device)
            bias = torch.randn(24, generator=rng).to(device)
            layer_out = torch.randn(batch, hidden, generator=rng).to(device, torch.bfloat16)
            vllm_x = x.view(1, batch, 4, hidden)
            vllm_phi = phi.transpose(0, 1).contiguous()
            vllm_layer_out = layer_out.view(1, batch, hidden)
            scale = torch.ones(3, dtype=torch.float32, device=device)
            pre_args = (phi, x, bias, 1.0, 1.0, 1.0, args.sinkhorn_iters, eps)
            vllm_args = (vllm_x, vllm_phi, scale, bias, 4, args.sinkhorn_iters, 1e-6, eps)

            if args.tiling_only:
                print(f"BEGIN vLLM HcPre N={batch} H={hidden}", flush=True)
                vllm_pre(*vllm_args)
                torch.npu.synchronize()
                print(f"END vLLM HcPre N={batch} H={hidden}", flush=True)
                continue

            post_options = {"post_tile": hidden, "pipeline": True, "pipeline_depth": 2} if args.full_h_double_post else {}
            def tilelang_pair(trace=False):
                if not trace:
                    residual, layer_in, post = mhc_pre(*pre_args, projection=route)
                    return layer_in, post, mhc_post(layer_out, post, residual, **post_options)
                with torch.profiler.record_function("fgw_pre"):
                    residual, layer_in, post = mhc_pre(*pre_args, projection=route)
                with torch.profiler.record_function("fgw_post"):
                    result = mhc_post(layer_out, post, residual, **post_options)
                return layer_in, post, result

            def vllm_pair(trace=False):
                if not trace:
                    layer_in, post, comb = vllm_pre(*vllm_args)
                    return layer_in, post, vllm_post(vllm_layer_out, vllm_x, post, comb)
                with torch.profiler.record_function("vllm_pre"):
                    layer_in, post, comb = vllm_pre(*vllm_args)
                with torch.profiler.record_function("vllm_post"):
                    result = vllm_post(vllm_layer_out, vllm_x, post, comb)
                return layer_in, post, result

            if args.sweep_pairs and args.batch is not None and batch != args.batch:
                continue
            if args.profile_dir and args.profile_batch is not None and batch != args.profile_batch:
                continue

            if tileops_repo:
                # Kernel caches belong to the workload being validated.
                tileops_pre = MHCPreFwdOp(1.0, 1.0, 1.0, args.sinkhorn_iters, eps)
                tileops_post = MHCPostFwdOp()

                def tilelang_pair():
                    residual, layer_in, post = tileops_pre(phi, x, bias)
                    return layer_in, post, tileops_post(layer_out, post, residual)

            if args.split_stages:
                if args.backend == "tilelang":
                    def pre_op():
                        return mhc_pre(*pre_args, projection=route)

                    residual, layer_in, post = pre_op()
                    expected = pre_reference(*pre_args)
                    torch.testing.assert_close((residual, layer_in, post), expected, atol=0.01, rtol=0.01)

                    def post_op():
                        return mhc_post(layer_out, post, residual, **post_options)

                    torch.testing.assert_close(
                        post_op(), post_reference(layer_out, post, residual), atol=0.01, rtol=0.01,
                    )
                else:
                    def pre_op():
                        return vllm_pre(*vllm_args)

                    layer_in, post, comb = pre_op()

                    def post_op():
                        return vllm_post(vllm_layer_out, vllm_x, post, comb)

                    if any(not torch.isfinite(tensor).all().item() for tensor in (layer_in, post, comb, post_op())):
                        raise RuntimeError(f"Non-finite vLLM AscendC output for B={batch}, hidden={hidden}")

                # The Post inputs stay resident and are prepared before the timed trials.
                for stage, op in (("pre", pre_op), ("post", post_op)):
                    def submit_stage():
                        for _ in range(args.pairs_per_event - 1):
                            op()
                        return op()

                    submit = op if args.pairs_per_event == 1 else submit_stage
                    latency = time_us(submit, torch, args.warmup, args.repeat) / args.pairs_per_event
                    if not math.isfinite(latency) or latency <= 0:
                        raise RuntimeError(f"Invalid {stage} event time for B={batch}, hidden={hidden}")
                    projection = projection_label if args.backend == "tilelang" else ""
                    writer.writerow((args.backend, batch, hidden, args.sinkhorn_iters,
                                     args.warmup, args.repeat, projection, stage, f"{latency:.6f}", eps, args.pairs_per_event))
                    output.flush()
                    print(f"{args.backend} {stage} B={batch} hidden={hidden}: {latency:.3f} us", flush=True)
                continue

            if args.backend != "vllm":
                actual = tilelang_pair()
                residual_ref, layer_ref, post_ref = pre_reference(*pre_args)
                expected = (layer_ref, post_ref, post_reference(layer_out, post_ref, residual_ref))
                if args.large_tokens:
                    residual, layer, post = mhc_pre(*pre_args, projection=route)
                    for name, observed, target in (
                        ("pre residual", residual, residual_ref),
                        ("pre layer", layer, layer_ref),
                        ("pre post weights", post, post_ref),
                        ("post with identical inputs", actual[2], post_reference(layer_out, post, residual)),
                        ("pair output", actual[2], expected[2]),
                    ):
                        # The composed BF16 output includes both stages' rounding errors.
                        atol = 0.02 if name == "pair output" else 0.01
                        try:
                            torch.testing.assert_close(observed, target, atol=atol, rtol=0.01)
                        except AssertionError as exc:
                            raise AssertionError(
                                f"{route} N={batch} H={hidden} {name}: {exc}"
                            ) from exc
                    pair_error = (actual[2].float() - expected[2].float()).abs().max().item()
                    print(f"{route} N={batch} H={hidden} pair max abs error: {pair_error:.6g}", flush=True)
                else:
                    torch.testing.assert_close(actual, expected, atol=0.01, rtol=0.01)
            if args.backend != "tilelang":
                try:
                    baseline = vllm_pair()
                    torch.npu.synchronize()
                except RuntimeError as exc:
                    raise RuntimeError(f"vLLM AscendC failed for B={batch}, hidden={hidden}: {exc}") from exc
                if any(not torch.isfinite(tensor).all().item() for tensor in baseline):
                    raise RuntimeError(f"Non-finite vLLM AscendC output for B={batch}, hidden={hidden}")

            if args.runner_ab_b2:
                variants = {}
                compare_simd = args.runner_ab_b2 == "simd"
                compare_k512 = args.runner_ab_b2 == "k512"
                compare_padding = (padding_sweep and not (compare_stores or compare_weights)) or args.runner_ab_b2 == "padding"
                compare_kernel = compare_simd or compare_k512 or compare_padding or compare_stores or compare_weights
                compare_pre = args.runner_ab_b2 != "post"
                if compare_simd:
                    flag = "TILEOPS_MHC_SIMD_PRE_REDUCE"
                    names = ("simt", "simd")
                elif compare_k512:
                    flag = "TILEOPS_MHC_PRE_K512"
                    names = ("k256", "k512")
                elif compare_padding:
                    flag = "TILEOPS_MHC_PRE_SKIP_PADDING"
                    names = ("baseline", "skip_padding")
                elif compare_stores:
                    flag = "TILEOPS_MHC_PRE_VALID_ROW_STORES"
                    names = ("baseline", "valid_row_stores")
                elif compare_weights:
                    flag = "TILEOPS_MHC_PRE_HOIST_WEIGHTS"
                    names = ("baseline", "hoisted_weights")
                else:
                    flag = f"TILEOPS_MHC_CPP_{args.runner_ab_b2.upper()}_RUNNER"
                    names = ("python", "native")
                saved = os.environ.get(flag)
                stream = torch.npu.Stream(device=device)
                stream.wait_stream(torch.npu.current_stream(device))
                try:
                    with torch.npu.stream(stream):
                        for enabled, name in zip(("0", "1"), names, strict=True):
                            os.environ[flag] = enabled
                            pre = MHCPreFwdOp(1.0, 1.0, 1.0, args.sinkhorn_iters, eps) if compare_pre else tileops_pre
                            post = tileops_post if compare_pre else MHCPostFwdOp()
                            residual, layer_in, weights = pre(phi, x, bias)
                            other_pre_outputs = pre(phi, x, bias)
                            first = post(layer_out, weights, residual)
                            second = post(layer_out, weights, residual)
                            stream.synchronize()
                            torch.testing.assert_close((residual, layer_in, weights, first, second),
                                                       (residual_ref, layer_ref, post_ref, expected[2], expected[2]),
                                                       atol=0.01, rtol=0.01)
                            torch.testing.assert_close(other_pre_outputs, (residual_ref, layer_ref, post_ref),
                                                       atol=0.01, rtol=0.01)
                            (kernel,) = (pre if compare_pre else post).iter_kernels()
                            active_runner = kernel._run_fused is not None
                            expected_runner = compare_kernel or enabled == "1"
                            if kernel._fused is None or active_runner != expected_runner:
                                raise RuntimeError(f"Unexpected TileOPs {args.runner_ab_b2} route for {name}")
                            if compare_simd and kernel._simd_reduce != (enabled == "1"):
                                raise RuntimeError(f"Unexpected reduction in TileOPs {name} Pre")
                            if compare_k512 and kernel._projection_chunk != (512 if enabled == "1" else 256):
                                raise RuntimeError(f"Unexpected projection split width in TileOPs {name} Pre")
                            if compare_padding and kernel._skip_padding != (enabled == "1"):
                                raise RuntimeError(f"Unexpected padding policy in TileOPs {name} Pre")
                            if compare_stores and kernel._valid_row_stores != (enabled == "1"):
                                raise RuntimeError(f"Unexpected workspace store policy in TileOPs {name} Pre")
                            if compare_weights and kernel._hoist_weights != (enabled == "1"):
                                raise RuntimeError(f"Unexpected weight loading policy in TileOPs {name} Pre")
                            if compare_kernel:
                                (post_kernel,) = post.iter_kernels()
                                if post_kernel._run_fused is None:
                                    raise RuntimeError("Pre kernel A/B requires the native Post runner")
                            if first.data_ptr() == second.data_ptr():
                                raise RuntimeError(f"{name} Post reused a live output")
                            if any(a.data_ptr() == b.data_ptr() for a, b in
                                   zip((residual, layer_in, weights), other_pre_outputs, strict=True)):
                                raise RuntimeError(f"{name} Pre reused a live output")
                            variants[name] = pre, post
                finally:
                    if saved is None:
                        os.environ.pop(flag, None)
                    else:
                        os.environ[flag] = saved
                del first, second, residual, layer_in, weights, other_pre_outputs
                if padding_sweep:
                    print(f"B={batch} H={hidden} {', '.join(variants)} passed non-default stream and fresh outputs",
                          flush=True)
                else:
                    measure_runner_ab(torch, variants, (phi, x, bias), layer_out,
                                      args.repeat, args.warmup, writer, batch, hidden)
                    continue

            if args.verify_b4_stream and not padding_sweep:
                expected_pre = residual_ref, layer_ref, post_ref
                stream = torch.npu.Stream(device=device)
                stream.wait_stream(torch.npu.current_stream(device))
                with torch.npu.stream(stream):
                    if tileops_repo:
                        first = tileops_pre(phi, x, bias)
                        first_out = tileops_post(layer_out, first[2], first[0])
                        second = tileops_pre(phi, x, bias)
                        second_out = tileops_post(layer_out, second[2], second[0])
                    else:
                        first = mhc_pre(*pre_args, projection=route)
                        first_out = mhc_post(layer_out, first[2], first[0])
                        second = mhc_pre(*pre_args, projection=route)
                        second_out = mhc_post(layer_out, second[2], second[0])
                if tileops_repo:
                    kernels = [k for op in (tileops_pre, tileops_post) for k in op.iter_kernels()]
                    if len(kernels) != 2 or any(not type(k).__module__.startswith(
                        "tileops._kernels.ascend."
                    ) for k in kernels):
                        raise RuntimeError(f"Expected two TileOPs Ascend kernels, got {kernels}")
                    fused = [getattr(k, "_fused", None) is not None for k in kernels]
                    if (source / "tileops/_kernels/ascend/sequence_modeling/_mhc_fused.py").is_file() and not all(fused):
                        raise RuntimeError("TileOPs candidate did not select both fused kernels")
                    native = [getattr(kernel, "_run_fused", None) is not None for kernel in kernels]
                    for stage, enabled, active in zip(
                        ("PRE", "POST"),
                        (os.getenv("TILEOPS_MHC_CPP_PRE_RUNNER"), os.getenv("TILEOPS_MHC_CPP_POST_RUNNER")),
                        native, strict=True,
                    ):
                        if enabled == "1" and not active:
                            raise RuntimeError(f"TileOPs candidate did not select the native {stage} runner")
                    print(f"TileOPs public entries from {source}, fused={fused}, native runners={native}", flush=True)
                stream.synchronize()
                for outputs in ((*first, first_out), (*second, second_out)):
                    torch.testing.assert_close(outputs, (*expected_pre, expected[2]), atol=0.01, rtol=0.01)
                if any(a.data_ptr() == b.data_ptr() for a, b in
                       zip((*first, first_out), (*second, second_out), strict=True)):
                    raise RuntimeError("B4 normal calls reused a live output on the non-default stream")
                del first, second, first_out, second_out, outputs
                print(f"B={batch} H={hidden} non-default stream and fresh outputs passed", flush=True)

            if args.sweep_pairs:
                pair = tilelang_pair if args.backend == "tilelang" else vllm_pair
                projection = projection_label if args.backend == "tilelang" else ""
                candidates = ((projection, pair),)
                if padding_sweep:
                    def make_pair(pre, post):
                        def run():
                            residual, layer_in, weights = pre(phi, x, bias)
                            return layer_in, weights, post(layer_out, weights, residual)

                        return run

                    candidates = tuple((name, make_pair(*ops)) for name, ops in variants.items())
                if args.compare_tileops_dispatch:
                    (pre_kernel,) = tileops_pre.iter_kernels()
                    (post_kernel,) = tileops_post.iter_kernels()

                    def kernel_pair():
                        residual, layer_in, post = pre_kernel(*pre_args)
                        return layer_in, post, post_kernel(layer_out, post, residual)

                    torch.testing.assert_close(kernel_pair(), expected, atol=0.01, rtol=0.01)
                    candidates = (("tileops_public", pair), ("tileops_kernel", kernel_pair))
                if args.allocator_ab_b4:
                    import fgw_mhc

                    original_allocator = fgw_mhc._USE_CPP_PRE_ALLOCATOR
                    allocators = {"python_pre": False, "cpp_pre": True}
                    for enabled in allocators.values():
                        fgw_mhc._USE_CPP_PRE_ALLOCATOR = enabled
                        residual, layer_in, post = mhc_pre(*pre_args, projection=route)
                        post_output = mhc_post(layer_out, post, residual)
                        torch.testing.assert_close((residual, layer_in, post, post_output),
                                                   (residual_ref, *expected), atol=0.01, rtol=0.01)
                    candidates = tuple((name, pair) for name in allocators)
                if args.compare_fresh_b4:
                    from bench_cube_b2 import prepare_fresh_pair

                    def prepare_pair(direct_launch, cpp_allocate=False):
                        fresh = prepare_fresh_pair(pre_args, layer_out, route,
                                                   direct_launch=direct_launch, cpp_allocate=cpp_allocate)

                        def run():
                            _, layer_in, post, output = fresh(phi, x, bias, layer_out)
                            return layer_in, post, output

                        actual = fresh(phi, x, bias, layer_out)
                        torch.testing.assert_close(actual, (residual_ref, *expected), atol=0.01, rtol=0.01)
                        next_outputs = fresh(phi, x, bias, layer_out)
                        if any(a.data_ptr() == b.data_ptr() for a, b in zip(actual, next_outputs, strict=True)):
                            raise RuntimeError("Fresh pair reused a live output buffer")
                        return run

                    candidates += (("cube_full_fresh", prepare_pair(False)),)
                    if args.compare_direct_b4:
                        candidates += (("cube_full_fresh_direct", prepare_pair(True)),)
                    if args.compare_allocate_b4:
                        candidates += (("cube_full_fresh_direct_cpp", prepare_pair(True, cpp_allocate=True)),)

                sizes = tuple(dict.fromkeys(args.sweep_pairs))
                cycles = 4 if args.allocator_ab_b4 else 1
                for cycle in range(1, cycles + 1):
                    for order, counts, paths in (("forward", sizes, candidates),
                                                 ("reverse", sizes[::-1], candidates[::-1])):
                        order_label = f"{cycle}-{order}" if args.allocator_ab_b4 else order
                        for count in counts:
                            for label, op in paths:
                                if args.allocator_ab_b4:
                                    fgw_mhc._USE_CPP_PRE_ALLOCATOR = allocators[label]
                                def submit():
                                    result = None
                                    for _ in range(count):
                                        result = op()
                                    return result

                                summarize_timing = (
                                    count == 32 and args.backend == "vllm"
                                    and os.getenv("FGW_MHC_VLLM_TIMING_DIAGNOSTICS") == "1"
                                )
                                telemetry = [] if collect_windows or summarize_timing else None
                                elapsed = time_us(op if count == 1 else submit, torch, args.warmup, args.repeat,
                                                  telemetry=telemetry)
                                if collect_windows:
                                    window_rows.extend(
                                        (batch, hidden, count, order_label, index, *sample)
                                        for index, sample in enumerate(telemetry, 1)
                                    )
                                if summarize_timing:
                                    print(f"vLLM timing B={batch} H={hidden} {order_label}, {len(telemetry)} windows",
                                          flush=True)
                                    for metric, series in zip(("event", "host_enqueue", "host_wall",
                                                               "caller_enqueue_cpu", "caller_wall_cpu"),
                                                              zip(*telemetry), strict=True):
                                        print(f"  {metric}: median {median(series) / count:.3f}, "
                                              f"range {min(series) / count:.3f} to {max(series) / count:.3f} us/pair",
                                              flush=True)
                                if not math.isfinite(elapsed) or elapsed <= 0:
                                    raise RuntimeError(f"Invalid event time for {count} pairs: {elapsed}")
                                per_pair = elapsed / count
                                writer.writerow((args.backend, batch, hidden, args.sinkhorn_iters, label,
                                                 count, order_label, f"{per_pair:.6f}"))
                                output.flush()
                                name = label if len(candidates) > 1 else args.backend
                                print(f"{name} B={batch} H={hidden} {count} pairs/event {order_label}: "
                                      f"{per_pair:.3f} us/pair", flush=True)
                if (
                    args.backend == "vllm" and (batch, hidden) == (4, 2560) and sizes == (32,)
                    and os.getenv("FGW_MHC_VLLM_SCHEDULER") == "1"
                ):
                    diagnose_vllm_scheduler(submit, torch, args.repeat, args.output.with_suffix(".scheduler.csv"))
                if (
                    args.backend == "vllm" and (batch, hidden) == (4, 2560) and 32 in sizes
                    and os.getenv("FGW_MHC_VLLM_TIMELINE") == "1"
                ):
                    directory = args.output.with_suffix(".timeline")

                    def submit_timeline_pairs():
                        for _ in range(31):
                            pair()
                        return pair()

                    before = time_us(submit_timeline_pairs, torch, args.warmup, args.repeat) / 32
                    profile_pair(pair, torch, torch_npu.profiler, directory,
                                 args.warmup, args.profile_steps)
                    after = time_us(submit_timeline_pairs, torch, args.warmup, args.repeat) / 32
                    with (directory / "timing-bracket.csv").open("w", newline="", encoding="utf-8") as target:
                        writer = csv.writer(target)
                        writer.writerow(("batch", "hidden", "pairs_per_event", "before_us", "after_us"))
                        writer.writerow((batch, hidden, 32, f"{before:.6f}", f"{after:.6f}"))
                    print(f"vLLM timeline B={batch} H={hidden}: before {before:.3f}, "
                          f"after {after:.3f} us/pair; trace {directory}", flush=True)
                    summarize_profile(directory, "vllm", args.profile_steps)
                if args.allocator_ab_b4:
                    fgw_mhc._USE_CPP_PRE_ALLOCATOR = original_allocator
                if args.tileops_host_profile:
                    import cProfile
                    import pstats

                    residual, _, weights = tileops_pre(phi, x, bias)
                    args.tileops_host_profile.mkdir(parents=True, exist_ok=True)
                    for stage, op, inputs in (
                        ("pre", tileops_pre, (phi, x, bias)),
                        ("post", tileops_post, (layer_out, weights, residual)),
                    ):
                        op(*inputs)
                        torch.npu.synchronize()
                        profiler = cProfile.Profile()
                        with profiler:
                            for _ in range(args.repeat):
                                op(*inputs)
                        torch.npu.synchronize()
                        report = args.tileops_host_profile / f"b{batch}-h{hidden}-{stage}.txt"
                        with report.open("w", encoding="utf-8") as target:
                            stats = pstats.Stats(profiler, stream=target).sort_stats("cumulative")
                            stats.print_stats()
                        print(f"Host profile: {report}", flush=True)
                        print(f"Host self time per call for B={batch} H={hidden} {stage} "
                              f"({args.repeat} calls, profiled)", flush=True)
                        ranked = sorted(stats.stats.items(), key=lambda row: row[1][2], reverse=True)
                        for (file, line, name), (_, count, self_time, cumulative, _) in ranked[:15]:
                            scale = 1e6 / args.repeat
                            print(f"  {self_time * scale:7.3f} us self  {cumulative * scale:7.3f} us cumulative  "
                                  f"{count:5d} calls  {Path(file).name}:{line}({name})", flush=True)
                continue

            if args.profile_dir:
                pair = tilelang_pair if args.backend == "tilelang" else vllm_pair
                def submit_profile_bracket():
                    for _ in range(args.pairs_per_event - 1):
                        pair()
                    return pair()

                bracket = pair if args.pairs_per_event == 1 else submit_profile_bracket
                directory = args.profile_dir / args.backend / f"b{batch}-h{hidden}"
                directory.mkdir(parents=True, exist_ok=True)
                timings = directory / "unprofiled-pair.csv"
                with timings.open("w", encoding="utf-8", newline="") as summary:
                    timing_writer = csv.writer(summary)
                    timing_writer.writerow(("backend", "batch", "hidden", "sinkhorn_iters",
                                            "warmup", "repeat", "phase", "pair_us", "pairs_per_event"))
                    for phase in ("before", "after"):
                        if phase == "after":
                            profile_pair(pair, torch, torch_npu.profiler, directory, args.warmup, args.profile_steps)
                        latency = time_us(bracket, torch, args.warmup, args.repeat) / args.pairs_per_event
                        if not math.isfinite(latency) or latency <= 0:
                            raise RuntimeError(f"Invalid unprofiled pair time for B={batch}, H={hidden}: {latency}")
                        timing_writer.writerow((args.backend, batch, hidden, args.sinkhorn_iters,
                                                args.warmup, args.repeat, phase, f"{latency:.6f}", args.pairs_per_event))
                        summary.flush()
                        print(f"{args.backend} B={batch} H={hidden} {phase} trace: {latency:.3f} us", flush=True)
                summarize_profile(directory, args.backend, args.profile_steps)
                print(f"Trace for {args.backend} B={batch} H={hidden}: {directory}", flush=True)
                continue

            if args.backend != "both":
                pair = tilelang_pair if args.backend == "tilelang" else vllm_pair
                def submit_pairs():
                    for _ in range(args.pairs_per_event - 1):
                        pair()
                    return pair()

                submit = pair if args.pairs_per_event == 1 else submit_pairs
                latency = time_us(submit, torch, args.warmup, args.repeat) / args.pairs_per_event
                if not math.isfinite(latency) or latency <= 0:
                    raise RuntimeError(f"Invalid event time for B={batch}, hidden={hidden}")
                writer.writerow((args.backend, batch, hidden, args.sinkhorn_iters,
                                 args.warmup, args.repeat, projection_label if args.backend == "tilelang" else "", f"{latency:.6f}", eps, args.pairs_per_event))
                output.flush()
                print(f"{args.backend} B={batch} hidden={hidden}: {latency:.3f} us", flush=True)
                continue

            diffs = []
            for fg, vv in zip(actual, baseline, strict=True):
                diffs.append((fg.float() - vv.reshape_as(fg).float()).abs().max().item())

            tilelang_us = time_us(tilelang_pair, torch, args.warmup, args.repeat)
            vllm_us = time_us(vllm_pair, torch, args.warmup, args.repeat)
            if min(tilelang_us, vllm_us) <= 0:
                raise RuntimeError(f"Invalid event time for B={batch}, hidden={hidden}")
            speedup = vllm_us / tilelang_us
            writer.writerow((
                batch, hidden, args.sinkhorn_iters, projection_label, f"{tilelang_us:.3f}", f"{vllm_us:.3f}",
                f"{speedup:.3f}", *(f"{diff:.6g}" for diff in diffs),
            ))
            output.flush()
            print(f"B={batch} hidden={hidden}: TileLang {tilelang_us:.3f} us, vLLM {vllm_us:.3f} us, {speedup:.3f}x", flush=True)


    if collect_windows:
        path = args.output.with_suffix(".windows.csv")
        with path.open("w", newline="", encoding="utf-8") as target:
            writer = csv.writer(target)
            writer.writerow(("batch", "hidden", "pairs_per_event", "order", "window",
                             "event_us", "host_enqueue_us", "host_wall_us",
                             "caller_enqueue_cpu_us", "caller_wall_cpu_us"))
            writer.writerows(window_rows)
        print(f"vLLM sweep windows: {len(window_rows)} samples in {path}", flush=True)


if __name__ == "__main__":
    main()
