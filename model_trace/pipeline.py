"""Independent profiler and semantic captures with optional OP-Model replay."""
import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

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
    p.add_argument("--replay", action="store_true", help="Replay trusted OP-Model cases with synthetic inputs")
    p.add_argument("--separate-runners", action="store_true", help="Cold-start each profile independently")
    p.add_argument("--capture-timing", action="store_true", help="Use instrumented overlap instead of profiling.json")
    p.add_argument("--op-model-root", type=Path)
    args = p.parse_args(argv)
    if args.device < 0 or not args.serve_file.is_file():
        p.error("Expected a nonnegative device and readable serve file")
    root = args.output.resolve()
    root.mkdir(parents=True)
    env = dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=str(args.device), ASCEND_VISIBLE_DEVICES=str(args.device))
    if args.op_model_root:
        env["PYTHONPATH"] = os.pathsep.join([str(args.op_model_root.resolve()), env.get("PYTHONPATH", "")])
    report = dict(status="running", stages={}, device=args.device, phase=args.phase, batch=args.batch_size,
                  inputs="synthetic", timing_source="capture", load_format=args.load_format)
    start = time.monotonic()

    def save():
        report["seconds"] = round(time.monotonic() - start, 2)
        tmp = root / "acceptance.tmp"
        tmp.write_text(json.dumps(report, indent=2))
        tmp.replace(root / "acceptance.json")

    def stage(name, module, *options, allow_failure=False):
        print(name, flush=True)
        info = report["stages"][name] = {}
        save()
        before = time.monotonic()
        with (root / (name + ".log")).open("w") as log:
            code = subprocess.run([sys.executable, "-u", "-m", module, *map(str, options)],
                                  env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        info.update(exit_code=code, seconds=round(time.monotonic() - before, 2))
        save()
        if code and not allow_failure:
            raise RuntimeError(f"{name} exited {code}, see {root}/{name}.log")
        return code

    options = []
    for key in ("rank", "phase", "batch_size", "prompt_len", "context"):
        if getattr(args, key) is not None:
            options.extend(["--" + key.replace("_", "-"), getattr(args, key)])
    shared = args.phase == "prefill" and not args.separate_runners
    base = root / "session" if shared else root

    def capture(name, *flags):
        folder = base / name
        if not shared:
            stage(name, "model_trace.native", "--serve-file", args.serve_file, *options, *flags,
                  "--artifacts", folder, "--output", folder / "trace_view.json")
        if args.require_pod or (folder / "pod.json").exists():
            pod = read(folder / "pod.json")
            stages = report["session"]["forwards"] if shared else report["stages"]
            stages[name]["pod"] = pod
            if not pod["calls"] or pod["mma_type"] != "fp4xfp4" or pod["provider"] != "deep_gemm_pod":
                raise ValueError("POD W4A4 not verified")
        return folder

    try:
        if shared:
            stage("session", "model_trace.native", "--serve-file", args.serve_file, *options,
                  "--series", "--artifacts", base)
            report["session"] = read(base / "series.json")
        baseline = capture("baseline", "--audit", "off")
        shutil.copyfile(baseline / "trace.json", root / "profiling.json")
        controls = ["--shapes-only"]
        folder = capture("discovery", "--discover-native", *controls)
        if not shared:
            stage("plan", "model_trace.vendor", folder)
        plan = folder / "native_plan.json"
        if read(plan):
            folder = capture("capture", "--native-plan", plan, *controls)
        report["artifacts"] = str(folder.relative_to(root))
        capture_info = read(folder / "dispatch.json")
        query = (args.prompt_len or 128) if args.phase == "prefill" else 1
        if (capture_info["phase"], capture_info["tokens"], capture_info["query_len"],
            capture_info["scheduled_tokens"], capture_info["weights"]) != (
                args.phase, args.batch_size, query, query * args.batch_size, "dummy"):
            raise ValueError("Unexpected scheduled batch or weight mode")
        report.update(query_len=query, scheduled_tokens=capture_info["scheduled_tokens"])
        for name in ("execution_graph.json", "device_graph.json", "trace_view.json"):
            if (folder / name).exists():
                shutil.copyfile(folder / name, root / name)
        graph = read(folder / "device_graph.json")
        check = report["kernels"] = check_streams(device_rows(baseline), graph)
        failed = args.verify and (check["differences"] or check["unlinked"])
        if args.replay:
            failed = replay(folder, root, stage, report) or failed
        if not args.capture_timing:
            if check["differences"]:
                report["fusion_skipped"] = "Kernel signatures differ across runs"
                failed = True
            else:
                from model_trace.fusion import generate
                report["concurrency"] = generate(folder, baseline, root / "profiling.json", root)
                report["timing_source"] = "profiling.json"
        report["status"] = "partial" if failed else "passed"
        if failed:
            raise SystemExit(1)
    except Exception as exc:
        report.update(status="failed", error=str(exc))
        raise
    finally:
        save()
        print(root / "acceptance.json", flush=True)


def replay(folder, root, stage, report):
    stage("cases", "op_model", "cases", folder / "execution_graph.json", "--version", 2,
          "-o", folder / "cases.json")
    shutil.copyfile(folder / "cases.json", root / "cases.json")
    manifest = read(folder / "cases.json")
    native = {c["case_id"] for c in manifest["cases"] if c["spec"]["context"].get("source") == "native"}
    results = {}
    failed = False
    if native:
        failed = bool(stage("native_replay", "op_model", "replay", folder, "--native-only",
                            "--verify-device", "--synthetic", allow_failure=True))
        if (folder / "replay_native.json").exists():
            stage("native_check", "model_trace.native_check", folder)
            # native_check rebuilds the view with case IDs and replay evidence.
            shutil.copyfile(folder / "trace_view.json", root / "trace_view.json")
            shutil.copyfile(folder / "native_check.json", root / "native_check.json")
            stats = report["native"] = read(folder / "native_check.json")["summary"]
            failed |= not (stats["calls"] == stats["device_matches"])
            results.update({r["case_id"]: r for r in read(folder / "replay_native.json")["results"]})
    failed |= bool(stage("operator_replay", "op_model", "replay", folder, "--synthetic", allow_failure=True))
    if (folder / "replay.json").exists():
        ordinary = read(folder / "replay.json")
        if ordinary["graph_id"] != manifest["graph_id"]:
            raise ValueError("Replay graph mismatch")
        results.update({r["case_id"]: r for r in ordinary["results"] if r["case_id"] not in native})
    rows = [results.get(c["case_id"], dict(case_id=c["case_id"], op=c["spec"]["op"], status="missing"))
            for c in manifest["cases"]]
    counts = report["replay"] = dict(Counter(r["status"] for r in rows))
    (root / "replay.json").write_text(json.dumps(dict(graph_id=manifest["graph_id"], summary=counts,
                                                      results=rows), indent=2))
    return failed or bool(set(counts) - {"passed", "structural", "other_device"})
