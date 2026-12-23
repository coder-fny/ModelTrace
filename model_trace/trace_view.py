"""Join host annotations with CANN streams using profiler flow IDs."""
from decimal import Decimal
from pathlib import Path
import json


def summarize(data, trace):
    events = trace if isinstance(trace, list) else trace["traceEvents"]
    nodes = data["nodes"]
    host, starts, ends, kernels = {}, {}, {}, []
    for e in events:
        if e.get("cat") == "async_npu" and e["ph"] in ("s", "f"):
            (starts if e["ph"] == "s" else ends)[e["id"]] = e
        if e["ph"] != "X":
            continue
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
    tasks = []
    for e in sorted(kernels, key=offset):
        src = sources.get(key(e))
        parent = None
        if src:
            parent = next((i for i, h in host.items()
                           if src["tid"] == h["tid"] and src["pid"] == h["pid"]
                           and 0 <= offset(src) - offset(h) <= h["dur"]), None)
        tasks.append(dict(name=e["name"], ts=offset(e), dur=e["dur"],
                          stream=e["tid"], kind=e["args"]["Task Type"], parent=parent))
    return dict(data, nodes=blocks, tasks=tasks)


def load_case(directory):
    return summarize(*(json.loads((directory / name).read_text())
                       for name in ("dispatch.json", "trace.json")))


def combine(directories, output):
    cases = [load_case(p) for p in directories]
    template = Path(__file__).with_name("trace_view.html").read_text(encoding="utf8")
    payload = json.dumps(cases).replace("<", r"\u003c")
    Path(output).write_text(template.replace("__TRACE_DATA__", payload), encoding="utf8")
    return cases


def build(directory):
    directory = Path(directory)
    data, = combine([directory], directory / "trace_view.html")
    print(f"{len(data['nodes'])} dispatch calls, {len(data['tasks'])} device tasks")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    combine(args.directories, args.output)
