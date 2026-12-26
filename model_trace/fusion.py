"""Rebuild Actual from the uninstrumented profile, preserving semantic capture files."""
import argparse
from collections import Counter
from decimal import Decimal
import json
from pathlib import Path

from model_trace.view.compare import compare
from model_trace.device_graph import build_graph, pack
from model_trace.graph.correlation import load_case


def raw_intervals(profile, graph):
    events = profile if isinstance(profile, list) else profile["traceEvents"]
    pids = {e["pid"] for e in events if e.get("name") == "process_name"
            and e.get("args", {}).get("name") == "Ascend Hardware"}
    if len(pids) != 1:
        raise ValueError("Expected one Ascend Hardware process")
    # CSV establishes which tasks are kernels. JSON retains sub-ns duration
    # precision, which matters for deciding whether two intervals intersect.
    cores = {n["device"]["core"] for n in graph["nodes"]}
    rows = {}
    excluded = Counter()
    for e in events:
        if e.get("ph") != "X" or e.get("pid") not in pids:
            continue
        args = e.get("args", {})
        core = args.get("Task Type")
        if core not in cores:
            if core and core.startswith(("AI_", "MIX_", "KERNEL_")):
                raise ValueError(f"Unexpected hardware kernel type {core}")
            excluded[core or "unknown"] += 1
            continue
        key = (int(args.get("Physic Stream Id", e["tid"])), int(args["Task Id"]),
               Decimal(str(e["ts"])), e["name"], core)
        if key in rows:
            raise ValueError(f"Duplicate hardware task {key}")
        rows[key] = Decimal(str(e["dur"]))
    intervals = {}
    for n in graph["nodes"]:
        start = Decimal(n["start"])
        key = n["stream"], n["task_id"], start, n["name"], n["device"]["core"]
        if key not in rows:
            raise ValueError(f"Missing profiling.json task {key}")
        duration = rows.pop(key)
        intervals[n["id"]] = start, start + duration
        n["duration_us"] = str(duration)
        n["device"]["duration_us"] = str(duration)
    if rows:
        raise ValueError(f"Unmapped profiling kernels: {len(rows)}")
    return intervals, dict(excluded)


def overlaps(intervals):
    active, pairs = {}, set()
    peak = 0
    for k, (start, end) in sorted(intervals.items(), key=lambda item: item[1][0]):
        if end <= start:
            raise ValueError(f"Non-positive duration at {k}")
        active = {i: stop for i, stop in active.items() if stop > start}
        pairs.update(tuple(sorted((i, k))) for i in active)
        active[k] = end
        peak = max(peak, len(active))
    return pairs, peak


def verify(trace, intervals, graph):
    expected = {n["id"]: n for n in graph["nodes"]}
    displayed, lanes = {}, {}
    for e in trace["traceEvents"]:
        if e["ph"] != "X" or e["pid"] != 1 or e.get("cat") in ("Phase", "Layer", "Module", "Operator"):
            continue
        a = e["args"]
        key = a["device_node"]
        n = expected[key]
        if (key in displayed or a["physical_stream"] != n["stream"] or a["kernel"] != n["name"]
                or a.get("graph_node") != n["operator_id"] or a["device"]["task"] != n["task_id"]):
            raise ValueError(f"Invalid displayed kernel {key}")
        displayed[key] = e["ts"], e["ts"] + e["dur"]
        lanes[key] = e["tid"]
    if displayed.keys() != intervals.keys() or displayed.keys() != expected.keys():
        raise ValueError("Displayed kernel set differs from profiling")
    original, peak = overlaps(intervals)
    rendered, actual_peak = overlaps(displayed)
    if original != rendered or peak != actual_peak or any(lanes[i] == lanes[j] for i, j in rendered):
        raise ValueError(f"Overlap mismatch: missing {len(original-rendered)}, extra {len(rendered-original)}")
    total = len(displayed)
    return dict(kernels=total, streams=dict(Counter(n["stream"] for n in expected.values())),
                peak=peak, pairs_checked=total*(total-1)//2, profiling_overlaps=len(original),
                displayed_overlaps=len(rendered), missing=0, extra=0,
                linked=sum(bool(n["operator_id"]) for n in expected.values()))


def align(folder, baseline, profile):
    case = load_case(folder)
    original = case["device_graph"]
    graph = build_graph(case, baseline)
    intervals, excluded = raw_intervals(json.loads(profile.read_bytes(), parse_float=Decimal), graph)
    graph["peak_concurrency"] = pack(graph["nodes"])
    graph["timing_source"] = "profiling.json"
    case["device_graph"] = graph
    trace = compare([case])
    stats = verify(trace, intervals, graph)
    stats["excluded"] = excluded
    if original and original.get("timing_source") == "capture":
        before, _ = overlaps({n["id"]: (Decimal(n["start"]), Decimal(n["start"])+Decimal(n["duration_us"]))
                              for n in original["nodes"]})
        after, _ = overlaps(intervals)
        stats.update(capture_overlaps=len(before), restored=len(after-before), removed=len(before-after))
    trace["concurrency"] = stats
    trace["timing"] = ("Actual uses profiling.json kernel overlap and ModelTrace annotations. "
                       "Ideal uses recorded operator dependencies. Widths are not elapsed time.")
    return trace, graph


def generate(folder, baseline, profile, output):
    """Convert an archived raw capture into the current two-file format."""
    from model_trace.artifacts import execution_graph, publish
    trace, device = align(folder, baseline, profile)
    graph = execution_graph(folder)
    graph["device_graph"] = device
    publish(output, trace, graph)
    return trace["concurrency"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    folder = args.run / json.loads((args.run/"acceptance.json").read_bytes())["artifacts"]
    if args.output.resolve() == folder.resolve():
        parser.error("Keep the capture directory separate")
    print(generate(folder, folder.parent/"baseline", args.run/"profiling.json", args.output))


if __name__ == "__main__":
    main()
