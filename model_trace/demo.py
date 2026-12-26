"""Generate a synthetic, offline fork/join example with the real Trace View exporter."""
import argparse
from pathlib import Path

from model_trace.artifacts import output_dir, publish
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
    tensor = dict(shape=[4, 8], dtype="float32", stride=[8, 1], storage_offset=0, layout="strided")
    for i, (name, kernel, stream, start, duration, parents) in enumerate(steps):
        op = "aten." + name
        deps = [f"op{j}" for j in parents]
        inputs = [dict(id=src, tensor=dict(tensor, tensor_id=src, storage_id=src)) for src in deps or ["input"]]
        out = dict(tensor, tensor_id=f"op{i}", storage_id=f"op{i}")
        calls[i] = dict(id=f"op{i}", op=op, kind="call_function", origin="synthetic",
                        inputs=inputs, output=out, deps=deps, module="layers.0.mlp", layer=0,
                        call=dict(args=[dict(edge=j) for j in range(len(inputs))], kwargs={},
                                  returns=dict(kind="output", path=[]), writes=[]))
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


def demo_trace(case=None):
    trace = compare([case or synthetic_case()])
    trace.update(synthetic=True, timing="Synthetic operator example. No recorded device events or latency.")
    for event in trace["traceEvents"]:
        if event.get("cat") == "NPU":
            event["cat"] = "Synthetic Kernel"
    return trace


def demo_graph(case):
    calls = case["flow_calls"]
    schemas = {}
    for call in calls:
        args = [dict(name="self")]
        if len(call["inputs"]) == 2:
            args.append(dict(name="other"))
        if call["op"] == "aten.add.Tensor":
            args.append(dict(name="alpha", kwarg_only=True, default=1))
        schemas[call["op"]] = dict(op=call["op"], arguments=args)
    run = dict(tokens=case["tokens"], context=0, rank=0, dp=1, ep=1, nodes=calls)
    return dict(graph_version=1, synthetic=True, model=case["model"], phase="example",
                capture_method="synthetic", schema_table=schemas, runs=[run], device_graph=case["device_graph"])


def main(argv=None):
    parser = argparse.ArgumentParser(prog="model-trace demo", description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/demo"))
    args = parser.parse_args(argv)
    try:
        root = output_dir(args.output)
    except ValueError as exc:
        parser.error(str(exc))
    case = synthetic_case()
    publish(root, demo_trace(case), demo_graph(case))


if __name__ == "__main__":
    main()
