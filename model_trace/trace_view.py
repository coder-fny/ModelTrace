"""Join host annotations with CANN streams using profiler flow IDs."""
from decimal import Decimal
from bisect import bisect_right
from pathlib import Path
import json

from model_trace.device_shapes import device_case, device_trace, launch_inputs


def summarize(data, trace):
    events = trace if isinstance(trace, list) else trace["traceEvents"]
    nodes = data["nodes"]
    host, starts, ends, kernels = {}, {}, {}, []
    device_flows = {}
    acl_launches = {}
    scopes = {"MTLayer": [], "MTModule": [], "MTTriton": [], "MTCommunication": [], "MTControl": [], "MTNative": [], "MTEntry": []}
    for e in events:
        if e.get("cat") == "HostToDevice" and e["ph"] == "f":
            device_flows[(e["pid"], e["tid"], e["ts"])] = e["id"]
        if e.get("cat") == "async_npu" and e["ph"] in ("s", "f"):
            (starts if e["ph"] == "s" else ends)[e["id"]] = e
        if e["ph"] != "X":
            continue
        if e["name"] == "Node@launch" or e["name"].startswith("AscendCL@aclrtLaunchKernel"):
            connection = e.get("args", {}).get("connection_id")
            if connection not in (None, -1):
                acl_launches.setdefault(connection, []).append(e)
        prefix, _, value = e["name"].partition("/")
        if prefix in scopes:
            scopes[prefix].append((value, e))
        if e["name"].startswith("MT/"):
            _, idx, op = e["name"].split("/", 2)
            if op != nodes[int(idx)]["op"]:
                raise ValueError("Trace marker mismatch")
            host[int(idx)] = e
        if e.get("args", {}).get("Task Type"):
            kernels.append(e)
    if set(host) != set(range(len(nodes))) or not kernels:
        raise ValueError("Incomplete Ascend trace: missing host markers or device tasks")
    base = min(Decimal(str(e["ts"])) for e in [*host.values(), *kernels])

    def offset(e):
        return float(Decimal(str(e["ts"])) - base)

    def key(e):
        return e["pid"], e["tid"], e["ts"]

    sources = {key(end): starts[i] for i, end in ends.items() if i in starts}
    # One CANN launch can yield multiple tasks on different streams.
    # Only propagate a unique async source within the same profiler flow.
    def group(e):
        flow = device_flows.get(key(e))
        connection = e["args"].get("connection_id")
        if flow is not None and connection not in (None, -1):
            return e["pid"], flow, connection, e["name"]

    anchors = {}
    for e in kernels:
        if group(e) and key(e) in sources:
            src = sources[key(e)]
            anchors.setdefault(group(e), {})[key(src)] = src
    blocks = [dict(**node, ts=offset(host[node["id"]]), dur=host[node["id"]]["dur"])
              for node in nodes]
    launches = [e for e in events if e.get("cat") == "cpu_op" and e["ph"] == "X"
                and e.get("args", {}).get("Input Dims")]
    def intervals(items):
        groups = {}
        for ident, event in items:
            groups.setdefault((event["pid"], event["tid"]), []).append(
                (offset(event), event["dur"], ident))
        result = {}
        for key_, rows in groups.items():
            rows.sort()
            ends = []
            for start, duration, ident in rows:
                ends.append(max(ends[-1] if ends else float("-inf"), start+duration))
            result[key_] = (rows, ends)
        return result

    def enclosing(index, event):
        rows, ends = index.get((event["pid"], event["tid"]), ([], []))
        t = offset(event)
        i = bisect_right(rows, (t, float("inf"))) - 1
        while i >= 0 and ends[i] >= t:
            start, duration, ident = rows[i]
            if start+duration >= t:
                yield ident
            i -= 1

    cpu = intervals(enumerate(launches))
    # Composite wrappers are deliberately expanded by NativeRecorder. Resolve
    # an invocation only when its own recorded child markers prove its ID.
    composites = data.get("composites", [])
    children = {}
    for node in nodes:
        if node.get("composite_id") is not None:
            children.setdefault(node["composite_id"], []).append(host[node["id"]])
    names = {c["id"]: c["op"].removesuffix(".default").replace(".", "::", 1)
             for c in composites}
    candidates = {}
    for cid, marks in children.items():
        # Use the interval index rather than comparing every pair of layers.
        for i in enclosing(cpu, marks[0]):
            launch = launches[i]
            if launch["name"] != names[cid]:
                continue
            left = offset(launch)
            right = left + launch["dur"]
            if all(m["pid"] == launch["pid"] and m["tid"] == launch["tid"]
                   and left <= offset(m) and offset(m) + m["dur"] <= right for m in marks):
                candidates.setdefault(i, set()).add(cid)
    wrappers = intervals((next(iter(ids)), launches[i]) for i, ids in candidates.items()
                         if len(ids) == 1)
    markers = intervals(host.items())
    ranges = {k: intervals(v) for k, v in scopes.items()}
    # AscendCL uses a separate profiler PID for the same host thread.
    # Direct vendor launches can lack async_npu but retain a connection ID.
    thread_pids = {}
    for marker in host.values():
        thread_pids.setdefault(marker["tid"], set()).add(marker["pid"])
    tasks = []
    excluded = []
    for e in sorted(kernels, key=offset):
        src = sources.get(key(e))
        parent = None
        launch = {}
        scope = {}
        links = anchors.get(group(e), {})
        if not src and len(links) == 1:
            src = next(iter(links.values()))
            scope["link"] = "shared_host_to_device_flow"
        if not src and not links:
            candidates = acl_launches.get(e["args"].get("connection_id"), ())
            if len(candidates) == 1:
                acl = candidates[0]
                pids = thread_pids.get(acl["tid"], ())
                if len(pids) == 1 and offset(acl) <= offset(e):
                    src = dict(acl, pid=next(iter(pids)))
                    scope["link"] = "acl_connection_id"
        if src:
            if next(enclosing(ranges["MTControl"], src), None) is not None:
                excluded.append((e["args"].get("Physic Stream Id", e["tid"]), e["args"].get("Task Id"),
                              Decimal(str(e["ts"])), e["name"]))
                continue
            for key_, index in ranges.items():
                if key_ == "MTNative":
                    paths = list(enclosing(index, src))
                    if paths:
                        scope[key_] = paths
                    continue
                hit = next(enclosing(index, src), None)
                if hit is not None:
                    if key_ == "MTTriton" and "/" in hit:
                        index_str, hit = hit.split("/", 1)
                        scope["launch_id"] = int(index_str)
                    scope[key_] = hit
            launch = min((launches[i] for i in enclosing(cpu, src)), key=lambda h: h["dur"], default={})
            parent = next(enclosing(markers, src), None)
            if parent is None and "launch_id" not in scope and "MTEntry" not in scope:
                # Nested Python dispatch can emit duplicate CPU ranges.
                # Require exactly one innermost composite, never a nearby op.
                ids = set(enclosing(wrappers, src))
                leaves = ids - {composites[cid]["parent"] for cid in ids}
                if len(leaves) == 1:
                    cid = leaves.pop()
                    if launch.get("name") == names[cid]:
                        scope["composite_id"] = cid
                        scope["composite_op"] = composites[cid]["op"]
        tasks.append(dict(name=e["name"], device_ts=str(e["ts"]), task_id=e["args"].get("Task Id"),
                          physical_stream=e["args"].get("Physic Stream Id", e["tid"]), launch=launch.get("name"), inputs=launch_inputs(launch), ts=offset(e), dur=e["dur"],
                          stream=e["tid"], kind=e["args"]["Task Type"], parent=parent, scope=scope))
    return dict(data, nodes=blocks, tasks=tasks, excluded_controls=excluded)


def load_case(directory):
    data = json.loads((directory / "dispatch.json").read_text())
    graph = directory / "execution_graph.json"
    if graph.exists():
        root = json.loads(graph.read_text())
        run = root["runs"][0]
        data["triton_nodes"] = {n["launch_id"]: n for n in run["nodes"] if n.get("origin") == "triton"
                                and "launch_id" in n}
        data["native_nodes"] = {n["id"]: n for n in run["nodes"]
                                if n.get("origin") == "native" and n["kind"] == "call_function"}
        chains = []
        for scope in root.get("composites", []):
            parent = scope["parent"]
            chains.append((chains[parent] if parent is not None else []) + [scope["op"]])
        for node in run["nodes"]:
            if "composite_id" in node:
                node["composite_path"] = chains[node["composite_id"]]
            if "dispatch_id" in node:
                target = data["nodes"][node["dispatch_id"]]
                if target["op"] != node["op"]:
                    raise ValueError("Execution graph does not match dispatcher capture")
                target["composite_path"] = node.get("composite_path")
                target["composite_id"] = node.get("composite_id")
                target["python_stack_id"] = node.get("python_stack_id")
                if target["python_stack_id"] is not None:
                    stack = data["python_stacks"][target["python_stack_id"]]
                    target["mla_prefill"] = "/attention/mla_v1.py:" in stack and " in _forward_prefill" in stack
                    target["force_eplb"] = "/force_eplb.py:" in stack
                target["op_context"] = node.get("op_context")
                target["kwargs"] = node.get("call", {}).get("kwargs", {})
                target["args"] = node.get("call", {}).get("args", [])
                target["module"] = node.get("module", "")
        data["parallel"] = {k: run.get(k, 1) for k in ("tp", "dp", "ep", "rank")}
        if run.get("tp", 1) > 1:
            data["parallel"]["tp_rank"] = run["tp_rank"]
        for dim in ("pp", "cp", "sp"):
            if run.get(dim, 1) > 1:
                data["parallel"][dim] = run[dim]
                if dim != "sp":
                    data["parallel"][dim + "_rank"] = run[dim + "_rank"]
        if "enable_force_eplb" in run:
            data["parallel"]["enable_force_eplb"] = run["enable_force_eplb"]
        if "phase" in run:
            data["parallel"].update(phase=run["phase"], query_len=run["query_len"])
        if "pod" in run:
            data["parallel"].update(pod="W4A4", physical_ep=1, routing=run["pod"]["routing"], engram=run["pod"]["engram"])
        if "ep_transport" in run:
            data["parallel"]["ep_rank"] = run["ep_rank"]
            data["parallel"]["ep_transport"] = run["ep_transport"]
        if "dcp" in run:
            data["parallel"]["dcp"] = run["dcp"]["world_size"]
            data["parallel"]["dcp_local_kv"] = run["dcp"]["local_kv_lens"][0]
        elif "local_context" in run and run.get("cp", 1) > 1:
            data["parallel"]["local_context"] = run["local_context"]
            data["parallel"]["history_range"] = run["history_range"]
        data["topk"] = root.get("model_config", {}).get("num_experts_per_tok") or 1
    result = summarize(data, json.loads((directory / "trace.json").read_text()))
    if (directory / "kernel_details.csv").exists():
        from model_trace.acceptance import device_index
        rows = device_index(directory)
        for key in result.pop("excluded_controls", ()):
            rows.pop(key, None)
        for task in result["tasks"]:
            key = task["physical_stream"], task["task_id"], Decimal(task["device_ts"]), task["name"]
            task["device_row"] = rows.pop(key, None)
        # Some CANN exports add anonymous AICPU events only to the timeline.
        # Keep them separate only if every named CSV task was matched exactly.
        if not rows:
            extras = [t for t in result["tasks"] if not t["device_row"]
                      and t["kind"] == t["name"] == "KERNEL_AICPU"
                      and t["parent"] is None and not t["launch"] and not t["scope"]]
            if extras:
                result["unmatched_aicpu"] = extras
                result["tasks"] = [t for t in result["tasks"] if t not in extras]
                print(f"Preserved {len(extras)} anonymous events in device_graph.unmatched_aicpu")
    if graph.exists():
        cases = directory / "cases.json"
        ids = {}
        if cases.exists():
            manifest = json.loads(cases.read_text())
            import hashlib
            graph_id = root.get("graph_id") or hashlib.sha256(graph.read_bytes()).hexdigest()
            if manifest.get("graph_id") != graph_id:
                raise ValueError("cases.json does not match execution_graph.json")
            ids = {ref["node"]: c["case_id"] for c in manifest["cases"] for ref in c["refs"]}
            report = directory / "native_check.json"
            if report.exists():
                verification = json.loads(report.read_text())
                if verification["graph_id"] != graph_id:
                    raise ValueError("Native verification graph mismatch")
                for row in verification["calls"]:
                    if row["node"] not in data["native_nodes"] or ids.get(row["node"]) != row["case_id"]:
                        raise ValueError("Native verification identity mismatch")
                    data["native_nodes"][row["node"]]["native_verification"] = {
                        "replay_" + key: row[key] for key in ("status", "device_match", "output_match", "shape_visible")}
        result["calls"] = {n["dispatch_id"]: n for n in run["nodes"] if "dispatch_id" in n}
        result["flow_calls"] = [n for n in run["nodes"] if n["kind"] == "call_function"]
        result["case_ids"] = ids
        result["device_graph"] = root.get("device_graph")
    return result


def combine(directories, output, *, streams=False, flows=False, focus=None, kernel_gap=4, timeline=False, ideal=None, compact=False, linked=False, match_line=False):
    cases = [load_case(p) for p in directories]
    if linked or match_line:
        ideal = "compare"
    if (not any((ideal, compact, streams, flows, focus, timeline)) and Path(output).suffix == ".json"
            and all(c.get("runner") and c.get("flow_calls") and
                    any(t.get("device_row") for t in c["tasks"]) for c in cases)):
        ideal = "compare"
    if ideal:
        from model_trace.ideal import ideal_trace
        if ideal == "compare":
            from model_trace.compare import compare
            trace = compare(cases)
            if linked:
                from model_trace.linked import html, match_ids
                if Path(output).suffix == ".html":
                    Path(output).write_text(html(trace))
                    return cases
                match_ids(trace)
            if match_line:
                from model_trace.linked import match_lines
                match_lines(trace)
        else:
            trace = ideal_trace(cases, by_layer=ideal == "layers")
        Path(output).write_text(json.dumps(trace, ensure_ascii=False, allow_nan=False))
        return cases
    if flows or focus or timeline:
        from model_trace.chrome import multistream, profile
        from model_trace.dataflow import connect
        trace = multistream(cases) if streams else profile([device_case(c) for c in cases])
        if timeline:
            from model_trace.dataflow import timeline_html
            connect(trace, cases)
            Path(output).write_text(timeline_html(trace, cases, focus))
            return cases
        if Path(output).suffix == ".html":
            from model_trace.dataflow import explorer
            connect(trace, cases)
            Path(output).write_text(explorer(trace, cases, focus))
            return cases
        connect(trace, cases, focus)
        if streams:
            from model_trace.dataflow import space_lanes
            space_lanes(trace, kernel_gap)
        print(trace["dataflow"])
        Path(output).write_text(json.dumps(trace, ensure_ascii=False, allow_nan=False))
        return cases
    if streams:
        from model_trace.chrome import write_streams
        write_streams(output, cases)
        return cases
    if Path(output).suffix == ".json":
        from model_trace.chrome import write
        write(output, [device_case(c) for c in cases])
        return cases
    template = Path(__file__).with_name("trace_view.html").read_text(encoding="utf8")
    payload = json.dumps([device_case(c) for c in cases]).replace("<", r"\u003c")
    Path(output).write_text(template.replace("__TRACE_DATA__", payload), encoding="utf8")
    return cases


def build(directory):
    directory = Path(directory)
    data, = combine([directory], directory / "trace_view.html")
    case = device_case(data)
    from model_trace.chrome import write
    if data.get("runner") and (directory / "execution_graph.json").exists():
        from model_trace.device_graph import attach
        from model_trace.chrome import write_streams
        data["device_graph"] = attach(directory, data)
        from model_trace.compare import compare
        write(directory / "trace_compact.json", [case])
        write_streams(directory / "trace_streams.json", [data])
        (directory / "trace_view.json").write_text(json.dumps(compare([data]), ensure_ascii=False, allow_nan=False))
    else:
        write(directory / "trace_view.json", [case])
    (directory / "device_trace.json").write_text(json.dumps(device_trace(case)))
    print(f"{len(case['tasks'])} device tasks")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    view = parser.add_mutually_exclusive_group()
    view.add_argument("--streams", action="store_true")
    view.add_argument("--compact", action="store_true")

    parser.add_argument("--flows", action="store_true", help="Add tensor flow arrows")
    parser.add_argument("--focus", help="Show only arrows incident to this operator ID")
    parser.add_argument("--kernel-gap", type=int, default=4, choices=range(21),
                        help="Spacer rows between kernel tracks in flow JSON (default 4)")
    parser.add_argument("--timeline", action="store_true", help="Interactive timeline HTML with adjustable spacing")
    view.add_argument("--match-line", action="store_true", help="Connect corresponding actual and ideal operators once")
    view.add_argument("--linked", action="store_true", help="Linked comparison JSON or interactive HTML")
    view.add_argument("--ideal", choices=("full", "layers", "compare"), help="Ideal operator dependency lanes")
    args = parser.parse_args()
    if args.match_line and (args.output.suffix != ".json" or args.timeline or args.focus or args.flows):
        parser.error("--match-line requires standalone JSON output")
    if args.linked and (args.output.suffix not in (".json", ".html") or args.timeline or args.focus or args.flows):
        parser.error("--linked requires standalone .json or .html output")
    if args.ideal and (args.output.suffix != ".json" or args.timeline or args.focus or args.streams):
        parser.error("--ideal requires JSON output and a separate view from --timeline/--focus/--streams")
    if args.timeline and args.output.suffix != ".html":
        parser.error("--timeline requires .html output")
    combine(args.directories, args.output, streams=args.streams or args.timeline, flows=args.flows,
            focus=args.focus, kernel_gap=args.kernel_gap, timeline=args.timeline, ideal=args.ideal, compact=args.compact, linked=args.linked, match_line=args.match_line)
