"""Compare single-trace batch projections with a second real decode capture."""
import argparse
from collections import Counter
from pathlib import Path

from model_trace.graph.device_shapes import project
from model_trace.graph.symbols import propagate
from model_trace.graph.correlation import load_case


def check(reference, validation):
    a, b = load_case(reference), load_case(validation)
    for key in ("model", "context", "parallel", "topk"):
        if a[key] != b[key]:
            raise ValueError(f"Different {key} in validation capture")
    if a["tokens"] == b["tokens"]:
        raise ValueError("Choose two different batch sizes")
    rules = propagate(a["nodes"], a["tokens"], a["topk"], a.get("batch_inputs", ()),
                      sp=a["parallel"].get("sp", 1),
                      dp=a["parallel"]["dp"] if a.get("native_routing") and a.get("virtual_ep") else 1,
                      query_len=a.get("query_len", 1), launches=a.get("triton_launches", ()))

    def decoder(case):
        return (n for n in case["nodes"] if n["layer"].startswith("Layer "))

    counts = Counter()
    for first, second in zip(decoder(a), decoder(b), strict=True):
        assert all(first[k] == second[k] for k in ("op", "layer", "module")), first["id"]
        counts["calls"] += 1
        rule = rules.get(first["id"])
        if not rule:
            continue
        out = second["output"]
        values = out if isinstance(out, list) else [out]
        actual = dict(inputs=[e["tensor"]["shape"] for e in second["inputs"]],
                      outputs=[v["shape"] for v in values if isinstance(v, dict) and "shape" in v])
        for side, shapes in actual.items():
            expected = project(rule[side], b["tokens"])
            assert expected == shapes, (first["layer"], first["op"], side, expected, shapes)
            for dims in rule[side]:
                counts["symbolic" if any(isinstance(d, str) for d in dims) else "fixed"] += 1
    if not counts["symbolic"]:
        raise ValueError("No batch axes inferred")
    print(dict(counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("validation", type=Path)
    args = parser.parse_args()
    check(args.reference, args.validation)
