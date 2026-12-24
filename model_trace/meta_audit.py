"""Per-call Meta checks using recorded inputs. Never a standalone Forward."""
import argparse
from collections import Counter
import json
from pathlib import Path

import torch

from model_trace.operators import operator_rows, signatures
from model_trace.cpu.registrations import add_options, register_native, resolve


def decode(value, inputs):
    if not isinstance(value, dict):
        return value
    if "edge" in value:
        return inputs[value["edge"]]
    kind = value["kind"]
    if kind in ("list", "tuple"):
        items = [decode(item, inputs) for item in value["items"]]
        return tuple(items) if kind == "tuple" else items
    if kind == "dict":
        return {k: decode(v, inputs) for k, v in value["items"].items()}
    if kind == "device":
        return torch.device("meta")
    if kind in ("dtype", "layout", "memory_format"):
        return getattr(torch, value["value"])
    raise ValueError(f"Unsupported argument {kind}")


def describe(value):
    if isinstance(value, (tuple, list)):
        return [describe(x) for x in value]
    if value is None:
        return None
    return [list(value.shape), str(value.dtype).removeprefix("torch.")]


def invoke(fn, call, metadata):
    inputs = [torch.empty_strided(t["shape"], t["stride"], dtype=getattr(torch, t["dtype"]),
                                  device="meta") for t in metadata]
    args = [decode(x, inputs) for x in call["args"]]
    kwargs = {k: decode(v, inputs) for k, v in call["kwargs"].items()}
    with torch.device("meta"):
        result = fn(*args, **kwargs)
    if any(t.device.type != "meta" for t in inputs):
        raise ValueError("non-meta input")
    return describe(result)


def audit(graph, trace):
    if len(graph["runs"]) != 1:
        raise ValueError("Expected a single captured run")
    nodes = {n["id"]: n for n in graph["runs"][0]["nodes"]}
    ids = [key for _, key in operator_rows(trace)]
    if not ids:
        raise ValueError("No recorded Operators")
    rows = []
    for i, (key, ref) in enumerate(zip(ids, signatures(trace), strict=True)):
        node = nodes[key]
        op = ref["operator"]
        tensors = [x["tensor"] for x in node["inputs"]]
        if op != node["op"] or [[t["shape"], t["dtype"]] for t in tensors] != ref["inputs"]:
            raise ValueError(f"Reference mismatch at {key}")
        row = dict(index=i, node=key, operator=op, inputs=ref["inputs"], expected=ref["outputs"])
        rows.append(row)
        fn = resolve(op)
        if fn is None:
            row.update(status="unsupported", reason="No exact dispatcher overload")
            continue
        try:
            actual = invoke(fn, node["call"], tensors)
            row["actual"] = actual
            if actual != ref["outputs"]:
                row["status"] = "different"
            elif actual is None:
                row["status"] = "no_return"
            else:
                row["status"] = "matched"
        except NotImplementedError as exc:
            row.update(status="unsupported", reason=str(exc)[:400])
        except Exception as exc:
            row.update(status="error", reason=f"{type(exc).__name__}: {exc}"[:400])
    return dict(mode="recorded_inputs_meta_only", independent_forward=False,
                checked="return shapes and dtypes only", phase=graph.get("phase"),
                query_len=graph.get("query_len"), summary=dict(Counter(r["status"] for r in rows)),
                rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("graph", "reference", "output"):
        parser.add_argument("--"+key, type=Path, required=True)
    add_options(parser, forward=False)
    args = parser.parse_args()
    register_native(args)
    result = audit(json.loads(args.graph.read_bytes()), json.loads(args.reference.read_bytes()))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, indent=2))
    print(result["summary"])


if __name__ == "__main__":
    main()
