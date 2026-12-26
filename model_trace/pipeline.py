"""Capture a Trace View and execution graph with independent device verification."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from model_trace.artifacts import execution_graph, output_dir, publish

from model_trace.graph.profiler import device_rows, signature


def read(path):
    return json.loads(path.read_text())


def check_streams(rows, graph):
    if graph["timing_source"] != "capture":
        raise ValueError("Expected independent capture timestamps")
    groups = defaultdict(lambda: ([], []))
    for row in rows:
        groups[row["stream"]][0].append(signature(row))
    for node in graph["nodes"]:
        groups[node["stream"]][1].append(signature(node["device"]))
    mismatches = []
    for stream, (left, right) in groups.items():
        if left != right:
            i = next((i for i, pair in enumerate(zip(left, right)) if pair[0] != pair[1]),
                     min(len(left), len(right)))
            mismatches.append(dict(stream=stream, first_index=i, counts=[len(left), len(right)],
                                   baseline=left[i:i+1], capture=right[i:i+1]))
    return dict(baseline=len(rows), captured=len(graph["nodes"]), differences=mismatches,
                unlinked=sum(not n["operator_id"] for n in graph["nodes"]),
                anonymous=len(graph.get("unmatched_aicpu", [])),
                shapes_visible=sum(r["input"] is not None and r["output"] is not None for r in rows))


def finish(folder, baseline, output, *, verify=False, capture_timing=False):
    """Check both captures before publishing a single consistent schedule."""
    graph = execution_graph(folder)
    check = check_streams(device_rows(baseline), graph["device_graph"])
    print("Kernel verification", "baseline", check["baseline"], "captured", check["captured"],
          "unlinked", check["unlinked"], "differing streams", len(check["differences"]), flush=True)
    if (check["differences"] and (verify or not capture_timing)) or (verify and check["unlinked"]):
        raise ValueError("Device verification failed. No capture published.")
    if capture_timing:
        trace = read(folder / "trace_view.json")
    else:
        from model_trace.fusion import align
        trace, graph["device_graph"] = align(folder, baseline, baseline / "trace.json")
    trace["verification"] = check
    publish(output, trace, graph)


def main(argv=None):
    p = argparse.ArgumentParser(prog="model-trace run", description=__doc__)
    p.add_argument("--serve-file", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--phase", choices=["prefill", "decode"], default="prefill")
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--prompt-len", type=int)
    p.add_argument("--context", type=int)
    p.add_argument("--load-format", choices=["dummy"], default="dummy")
    p.add_argument("--require-pod", action="store_true")
    p.add_argument("--verify", action="store_true", help="Fail on stream differences or unlinked kernels")
    p.add_argument("--separate-runners", action="store_true", help="Cold-start each profile independently")
    p.add_argument("--capture-timing", action="store_true", help="Use instrumented overlap instead of baseline")
    args = p.parse_args(argv)
    if args.device < 0 or not args.serve_file.is_file():
        p.error("Expected a nonnegative device and readable serve file")
    try:
        root = output_dir(args.output).resolve()
    except ValueError as exc:
        p.error(str(exc))
    env = dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=str(args.device), ASCEND_VISIBLE_DEVICES=str(args.device))

    def stage(name, module, *options):
        print(name, flush=True)
        subprocess.run([sys.executable, "-u", "-m", module, *map(str, options)], env=env, check=True)

    options = []
    for key in ("rank", "phase", "batch_size", "prompt_len", "context"):
        if getattr(args, key) is not None:
            options.extend(["--" + key.replace("_", "-"), getattr(args, key)])
    shared = args.phase == "prefill" and not args.separate_runners
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root.parent, prefix=".capture-") as tmp:
        base = Path(tmp) / "session" if shared else Path(tmp)

        def capture(name, *flags):
            folder = base / name
            if not shared:
                stage(name, "model_trace.native", "--serve-file", args.serve_file, *options, *flags,
                      "--artifacts", folder, "--output", folder / "trace_view.json")
            if args.require_pod or (folder / "pod.json").exists():
                pod = read(folder / "pod.json")
                if not pod["calls"] or pod["mma_type"] != "fp4xfp4" or pod["provider"] != "deep_gemm_pod":
                    raise ValueError("POD W4A4 not verified")
            return folder

        if shared:
            stage("session", "model_trace.native", "--serve-file", args.serve_file, *options,
                  "--series", "--artifacts", base)
        baseline = capture("baseline", "--audit", "off")
        folder = capture("discovery", "--discover-native", "--shapes-only")
        if not shared:
            stage("plan", "model_trace.vendor", folder)
        plan = folder / "native_plan.json"
        if read(plan):
            folder = capture("capture", "--native-plan", plan, "--shapes-only")
        info = read(folder / "dispatch.json")
        query = (args.prompt_len or 128) if args.phase == "prefill" else 1
        if (info["phase"], info["tokens"], info["query_len"], info["scheduled_tokens"], info["weights"]) != (
                args.phase, args.batch_size, query, query * args.batch_size, "dummy"):
            raise ValueError("Unexpected scheduled batch or weight mode")
        finish(folder, baseline, root, verify=args.verify, capture_timing=args.capture_timing)
