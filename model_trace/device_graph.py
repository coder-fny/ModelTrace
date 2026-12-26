"""Compute-only device graph. Logical lanes are reused across physical streams."""
from collections import Counter, defaultdict, deque
from decimal import Decimal
import json
from pathlib import Path

from model_trace.graph.profiler import device_rows, signature
from model_trace.graph.kernel_io import kernel_io


def pack(nodes):
    """Compress [start,end) intervals into maximal cliques, retaining every overlap."""
    active = {}
    step = 0
    for node in nodes:
        start = Decimal(node["start"])
        end = start + Decimal(node["duration_us"])
        if end <= start:
            raise ValueError("Kernel has no positive device duration")
        expired = [i for i, (stop, _) in active.items() if stop <= start]
        if expired:
            step += 1
            for i in expired:
                del active[i]
        for _, other in active.values():
            other["width"] = step - other["step"] + 1
        lane = 0
        while lane in active:
            lane += 1
        node.update(lane=lane, step=step, width=1)
        active[lane] = end, node
    return max((n["lane"]+1 for n in nodes), default=0)


def build_graph(case, baseline=None):
    # A separate uninstrumented run can supply the observed overlap only after
    # validating every physical stream's kernel sequence and visible shapes.
    streams = defaultdict(deque)
    if baseline is not None:
        for r in device_rows(baseline):
            streams[r["stream"]].append(r)
    nodes, edges, previous = [], [], {}
    positions = Counter()
    for t in case["tasks"]:
        row = t.get("device_row")
        if not row:
            if t["kind"].startswith(("KERNEL_", "AI_", "MIX_")):
                raise ValueError("Missing kernel_details.csv entry for " + t["name"])
            continue
        stream = row["stream"]
        if baseline is not None:
            if not streams[stream] or signature(row) != signature(streams[stream][0]):
                raise ValueError(f"Baseline mismatch on stream {stream} at {positions[stream]}")
            measured = streams[stream].popleft()
        else:
            measured = row
        call = case.get("triton_nodes", {}).get(t["scope"].get("launch_id")) or (
            case.get("calls", {}).get(t["parent"]) or
            case.get("native_nodes", {}).get(t["scope"].get("MTEntry"), {}))
        ident = f"k{len(nodes)}"
        node = dict(id=ident, name=row["name"], stream=stream, stream_index=positions[stream],
                    task_id=measured["task"], start=measured["start"],
                    duration_us=measured["duration_us"], operator_id=call.get("id"),
                    simulated=(call.get("op_context") or {}).get("source") == "simulated",
                    device=measured)
        if not node["operator_id"]:
            scope = t.get("scope", {})
            if "composite_id" in scope:
                node.update(owner_kind="composite", composite_id=scope["composite_id"],
                            composite_op=scope["composite_op"])
            elif scope.get("MTModule"):
                node["owner_kind"] = "module"
            if "owner_kind" in node:
                node["owner_module"] = scope.get("MTModule")
                node["owner_link"] = scope.get("link", "async_npu")
        nodes.append(node)
        if stream in previous:
            edges.append(dict(source=previous[stream], target=ident, type="stream_order"))
        previous[stream] = ident
        positions[stream] += 1
    if any(streams.values()):
        raise ValueError("Additional baseline kernels")
    launches = {c["id"]: c for c in case.get("triton_nodes", {}).values()}
    counts = Counter(n["operator_id"] for n in nodes)
    for n in nodes:
        op = n["operator_id"]
        # A launch's tensor boundary cannot be assigned to each subkernel.
        if n["simulated"] or (op in launches and counts[op] != 1):
            continue
        io = kernel_io(n["device"], launches.get(op, {}))
        if io:
            n["io"] = io
    nodes.sort(key=lambda n: Decimal(n["start"]))
    peak = pack(nodes)
    calls = list(case.get("calls", {}).values()) + list(case.get("triton_nodes", {}).values())
    calls.extend(case.get("native_nodes", {}).values())
    tensor_edges = [dict(source=src, target=n["id"], type="tensor")
                    for n in calls for src in n.get("deps", [])]
    return dict(version=1, streams=sorted(positions), nodes=nodes, edges=edges,
                tensor_edges=tensor_edges, peak_concurrency=peak,
                **({"unmatched_aicpu": case["unmatched_aicpu"]} if case.get("unmatched_aicpu") else {}),
                timing_source="baseline" if baseline is not None else "capture")


def attach(directory, case=None, baseline=None):
    from model_trace.graph.correlation import load_case
    directory = Path(directory)
    graph = build_graph(case or load_case(directory), baseline)
    path = directory / "execution_graph.json"
    root = json.loads(path.read_text())
    if len(root["runs"]) != 1:
        raise ValueError("Expected a single native capture")
    if root.get("device_graph") != graph:
        if (directory / "cases.json").exists():
            raise ValueError("Attach device graph before generating cases")
        root["device_graph"] = graph
        path.write_text(json.dumps(root, allow_nan=False))
    (directory / "device_graph.json").write_text(json.dumps(graph, allow_nan=False))
    return graph


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    graph = attach(args.folder, baseline=args.baseline)
    print(args.folder, graph["streams"], graph["peak_concurrency"])
