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
    scopes = {"MTLayer": [], "MTModule": [], "MTTriton": [], "MTCommunication": []}
    for e in events:
        if e.get("cat") == "async_npu" and e["ph"] in ("s", "f"):
            (starts if e["ph"] == "s" else ends)[e["id"]] = e
        if e["ph"] != "X":
            continue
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
    markers = intervals(host.items())
    ranges = {k: intervals(v) for k, v in scopes.items()}
    tasks = []
    for e in sorted(kernels, key=offset):
        src = sources.get(key(e))
        parent = None
        launch = {}
        scope = {}
        if src:
            for key_, index in ranges.items():
                hit = next(enclosing(index, src), None)
                if hit is not None:
                    if key_ == "MTTriton" and "/" in hit:
                        index_str, hit = hit.split("/", 1)
                        scope["launch_id"] = int(index_str)
                    scope[key_] = hit
            launch = min((launches[i] for i in enclosing(cpu, src)), key=lambda h: h["dur"], default={})
            parent = next(enclosing(markers, src), None)
        tasks.append(dict(name=e["name"], launch=launch.get("name"), inputs=launch_inputs(launch), ts=offset(e), dur=e["dur"],
                          stream=e["tid"], kind=e["args"]["Task Type"], parent=parent, scope=scope))
    return dict(data, nodes=blocks, tasks=tasks)


def load_case(directory):
    data = json.loads((directory / "dispatch.json").read_text())
    graph = directory / "execution_graph.json"
    if graph.exists():
        root = json.loads(graph.read_text())
        run = root["runs"][0]
        for node in run["nodes"]:
            if "dispatch_id" in node:
                target = data["nodes"][node["dispatch_id"]]
                if target["op"] != node["op"]:
                    raise ValueError("Execution graph does not match dispatcher capture")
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
        if "ep_transport" in run:
            data["parallel"]["ep_rank"] = run["ep_rank"]
        if "dcp" in run:
            data["parallel"]["dcp"] = run["dcp"]["world_size"]
            data["parallel"]["dcp_local_kv"] = run["dcp"]["local_kv_lens"][0]
        elif "local_context" in run and run.get("cp", 1) > 1:
            data["parallel"]["local_context"] = run["local_context"]
            data["parallel"]["history_range"] = run["history_range"]
        data["topk"] = root.get("model_config", {}).get("num_experts_per_tok") or 1
    return summarize(data, json.loads((directory / "trace.json").read_text()))


def combine(directories, output):
    cases = [load_case(p) for p in directories]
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
    write(directory / "trace_view.json", [case])
    (directory / "device_trace.json").write_text(json.dumps(device_trace(case)))
    print(f"{len(case['tasks'])} device tasks")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    combine(args.directories, args.output)
