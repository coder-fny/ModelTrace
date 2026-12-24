"""Per-call Meta checks using recorded inputs. Never a standalone Forward."""
import argparse
from collections import Counter
import json
from pathlib import Path

import torch

from model_trace.operators import signatures


def decode(value, inputs):
    if not isinstance(value, dict):
        return value
    if "edge" in value:
        return inputs[value["edge"]]
    kind = value["kind"]
    if kind in ("list", "tuple"):
        items = [decode(item, inputs) for item in value["items"]]
        return tuple(items) if kind == "tuple" else items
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


def invoke(op, call, metadata, wrappers):
    fn = wrappers.get(op)
    if fn is None and op.startswith("native.ops."):
        name = op.split(".")[-1]
        fn = getattr(torch.ops.vllm_ascend, name).default
    elif fn is None:
        namespace, name, overload = op.split(".")
        fn = getattr(getattr(getattr(torch.ops, namespace), name), overload)
    inputs = [torch.empty_strided(t["shape"], t["stride"], dtype=getattr(torch, t["dtype"]),
                                  device="meta") for t in metadata]
    args = [decode(x, inputs) for x in call["args"]]
    kwargs = {k: decode(v, inputs) for k, v in call["kwargs"].items()}
    if op.startswith("native.ops.quant"):
        # The external DSL positional ABI includes optional sequence metadata.
        split = 6 if name == "quant_sparse_lightning_indexer" else 5
        fields = ("cu_seqlens_q", "cu_seqlens_k", "seqused_q", "seqused_k",
                  "cmp_residual_k", "block_table", "output_idx_offset", "metadata")
        kwargs.update(zip(fields, args[split:], strict=True))
        args = args[:split]
    if op.startswith("native.ops.mixed_quant_sparse_flash_mla."):
        kwargs.pop("out")
        kwargs.pop("lse")
    with torch.device("meta"):
        result = fn(*args, **kwargs)
    if any(t.device.type != "meta" for t in inputs):
        raise ValueError("non-meta input")
    return describe(result)


def audit(graph, trace, wrappers):
    if len(graph["runs"]) != 1:
        raise ValueError("Expected a single captured run")
    nodes = {n["id"]: n for n in graph["runs"][0]["nodes"]}
    ids = {}
    for e in sorted(trace["traceEvents"], key=lambda e: e.get("ts", 0)):
        if e.get("cat") == "Operator" and e["ph"] == "X" and e["pid"] == 1:
            for arg in e["args"].get("concurrent", [e["args"]]):
                ids[arg["graph_node"]] = None
    rows = []
    for i, (key, ref) in enumerate(zip(ids, signatures(trace), strict=True)):
        node = nodes[key]
        op = ref["operator"]
        tensors = [x["tensor"] for x in node["inputs"]]
        if op != node["op"] or [[t["shape"], t["dtype"]] for t in tensors] != ref["inputs"]:
            raise ValueError(f"Reference mismatch at {key}")
        row = dict(index=i, node=key, operator=op, inputs=ref["inputs"], expected=ref["outputs"])
        rows.append(row)
        buffer_check = op == "native.ops.mixed_quant_sparse_flash_mla.mixed_quant_sparse_flash_mla"
        if buffer_check:
            row["expected_buffers"] = [ref["inputs"][node["call"]["kwargs"][k]["edge"]] for k in ("out", "lse")]
        if op in wrappers:
            row["method"] = "allocation_wrapper"
        elif op.startswith("native.ops.") and hasattr(torch.ops.vllm_ascend, op.split(".")[-1]):
            row["method"] = "packaged_attention_fake"
        elif op.startswith(("triton.", "native.")):
            row.update(status="unsupported", reason="No dispatcher overload for this recorded entry")
            continue
        try:
            row.setdefault("method", "dispatcher_meta")
            actual = invoke(op, node["call"], tensors, wrappers)
            row["actual"] = actual
            if buffer_check:
                row["status"] = "buffers_matched" if actual == row["expected_buffers"] else "different"
            elif actual != ref["outputs"]:
                row["status"] = "different"
            elif actual is None:
                row["status"] = "no_return"
            else:
                row["status"] = "matched"
        except Exception as exc:
            row.update(status="error", reason=f"{type(exc).__name__}: {exc}"[:400])
    return dict(mode="recorded_inputs_meta_only", independent_forward=False,
                checked="return shapes and dtypes only", phase=graph["phase"],
                query_len=graph["query_len"], summary=dict(Counter(r["status"] for r in rows)),
                rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("graph", "reference", "ascend", "npu", "output"):
        parser.add_argument("--"+key, type=Path, required=True)
    args = parser.parse_args()
    graph = json.loads(args.graph.read_bytes())
    from model_trace.cpu.ascend_meta import load, wrappers
    libraries = load(args.ascend, args.npu, graph["schema_table"])
    result = audit(graph, json.loads(args.reference.read_bytes()), wrappers(args.ascend))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, indent=2))
    print(result["summary"])


if __name__ == "__main__":
    main()
