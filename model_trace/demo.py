"""Generate a synthetic, offline fork/join example with the real Trace View exporter."""
import argparse
import json
from pathlib import Path

from model_trace.view.compare import compare
from model_trace.device_graph import build_graph


def synthetic_case():
    """Small deterministic DAG with three overlapping pointwise operations."""
    calls, tasks, nodes = {}, [], []
    steps = [
        ("abs.default", "Abs", 0, 0, 1, []),
        ("sin.default", "Sin", 0, 1, 3, [0]),
        ("cos.default", "Cos", 1, 1, 2, [0]),
        ("neg.default", "Neg", 2, 2, 1, [0]),
        ("add.Tensor", "Add", 0, 4, 1, [1, 2]),
        ("mul.Tensor", "Mul", 0, 5, 1, [4, 3]),
    ]
    tensor = dict(shape=[4, 8], dtype="float32", stride=[8, 1])
    for i, (name, kernel, stream, start, duration, parents) in enumerate(steps):
        op = "aten." + name
        deps = [f"op{j}" for j in parents]
        inputs = [dict(id=src, tensor=dict(tensor, tensor_id=src)) for src in deps or ["input"]]
        out = dict(tensor, tensor_id=f"op{i}")
        calls[i] = dict(id=f"op{i}", op=op, inputs=inputs, output=out, deps=deps,
                        call=dict(args=[dict(edge=j) for j in range(len(inputs))], kwargs={}, writes=[]))
        nodes.append(dict(id=i, op=op, layer="Layer 0", module="layers.0.mlp", inputs=inputs,
                          output=out, weights=[], deps=parents))
        device = dict(name=kernel, stream=stream, start=start, duration_us=duration, task=i,
                      input=["4,8"] * len(inputs), output=["4,8"], core="synthetic", op=op)
        tasks.append(dict(name=kernel, kind="synthetic", stream=stream, scope={}, parent=i,
                          ts=start, dur=duration, launch=None, inputs=[[4, 8]] * len(inputs), device_row=device))
    case = dict(model="Synthetic fork/join", parallel=dict(phase="example"), tokens=4, context=0,
                dtype="float32", nodes=nodes, tasks=tasks, calls=calls, flow_calls=list(calls.values()))
    case["device_graph"] = dict(build_graph(case), timing_source="synthetic")
    return case


def demo_trace():
    trace = compare([synthetic_case()])
    trace.update(synthetic=True, timing="Synthetic operator example. No recorded device events or latency.")
    for event in trace["traceEvents"]:
        if event.get("cat") == "NPU":
            event["cat"] = "Synthetic Kernel"
    return trace


def main(argv=None):
    parser = argparse.ArgumentParser(prog="model-trace demo", description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("trace_view.json"),
                        help="New JSON file or directory for trace_view.json")
    args = parser.parse_args(argv)
    path = args.output
    if path.is_dir() or not path.suffix:
        path = path / "trace_view.json"
    if path.suffix != ".json":
        parser.error("expected a .json file or directory")
    path.parent.mkdir(exist_ok=True, parents=True)
    payload = json.dumps(demo_trace(), ensure_ascii=False).encode()
    try:
        with path.open("xb") as out:
            out.write(payload)
    except FileExistsError:
        parser.error(f"{path} already exists, choose a new output")
    print(path)


if __name__ == "__main__":
    main()
