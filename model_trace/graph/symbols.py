"""Propagate decode batch axes through dispatcher tensor identities."""
from math import prod


def _reshape(before, after, axis, batch):
    # Only fold/unfold a batch-major group with its trailing feature axes.
    if prod(before) != prod(after) or not prod(after):
        return None
    prefix = prod(before[:axis])
    candidates = [i for i, n in enumerate(after)
                  if prod(after[:i]) == prefix and n % batch == 0]
    if len(candidates) == 1:
        return candidates[0]
    return None


def _transfer(op, args, before, axis, after, batch):
    if not after or not before:
        return None
    if op in ("view", "reshape", "_unsafe_view", "flatten", "unflatten"):
        return _reshape(before, after, axis, batch)
    if op == "transpose" and len(args) >= 3:
        a, b = (d % len(before) for d in args[1:3])
        return b if axis == a else a if axis == b else axis
    if op == "permute" and len(args) >= 2:
        dims = args[1]["items"]
        return [d % len(before) for d in dims].index(axis)
    if op == "unsqueeze" and len(args) >= 2:
        return axis + int(args[1] % len(after) <= axis)
    if op == "squeeze":
        if before[axis] == 1:
            return None
        if len(args) > 1 and isinstance(args[1], int):
            return axis - int(len(after) < len(before) and args[1] % len(before) < axis)
        return axis - before[:axis].count(1)
    if op in ("sum", "mean", "amax", "amin", "argmax", "argmin", "select",
              "nonzero", "masked_select", "index", "gather", "repeat", "expand"):
        return None
    # Token-preserving operations including opaque fused calls. Never promote
    # a second axis merely because its size coincides with the current batch.
    if axis < len(after) and before[axis] == after[axis]:
        return axis
    return None


def propagate(nodes, batch, topk, seeds=(), *, tensor_axes=None, launches=(), sp=1, dp=1, query_len=1):
    from model_trace.graph.device_shapes import runner_shapes
    requests = batch
    batch *= query_len
    symbols = {} if tensor_axes is None else tensor_axes
    symbols.update({tid: (seeds[tid] if isinstance(seeds, dict) else 0, "B") for tid in seeds})
    # Infer the output buffer of an out-parameter attention call and its
    # allocation views. KV storage never acquires a batch axis this way.
    for node in reversed(nodes):
        op = node["op"].split(".")[1]
        if op == "unified_attention_with_output":
            for write in node.get("writes", ()):
                t = write["tensor"]
                if t["shape"] and t["shape"][0] == batch:
                    symbols[t["tensor_id"]] = (0, "B")
        out = node["output"]
        if op in ("view", "reshape") and isinstance(out, dict) and out.get("tensor_id") in symbols:
            t = node["inputs"][0]["tensor"]
            axis = _reshape(out["shape"], t["shape"], symbols[out["tensor_id"]][0], batch)
            if axis is not None:
                factor = t["shape"][axis] // batch
                symbols[t["tensor_id"]] = (axis, "B" if factor == 1 else f"{factor}B")
    aliases = {}
    rules = {}

    def alias(t):
        return (t.get("storage_id"), t.get("storage_offset"), tuple(t["shape"]), tuple(t.get("stride", [])))

    def remember(t, shape):
        labels = [(i, x) for i, x in enumerate(shape) if isinstance(x, str)]
        if len(labels) == 1:
            if t.get("tensor_id"):
                symbols[t["tensor_id"]] = labels[0]
            if t.get("storage_id"):
                aliases[alias(t)] = labels[0]

    # Expert group counts are fixed even when the batch equals the group count.
    fixed = set()
    for node in nodes:
        rule = runner_shapes(node, batch, topk, sp, dp)
        if not rule:
            continue
        op = node["op"].split(".")[1]
        args = node.get("args", [])
        parents = []
        sources = set()
        fixed_cast = op in ("to", "_to_copy") and any(
            e["tensor"].get("tensor_id") in fixed for e in node["inputs"])
        for edge, dims in zip(node["inputs"], rule["inputs"]):
            t = edge["tensor"]
            if edge.get("weight") or t.get("tensor_id") in fixed:
                dims[:] = t["shape"]
                continue
            ref = symbols.get(t.get("tensor_id")) or aliases.get(alias(t))
            if ref and ref[0] < len(dims):
                axis, symbol = ref
                dims[:] = t["shape"]
                dims[axis] = symbol
                sources.add("dependency")
            remember(t, dims)
            for i, x in enumerate(dims):
                if isinstance(x, str) and x != "B+1":
                    parents.append((t["shape"], i))
        outputs = node["output"]
        outputs = [t for t in (outputs if isinstance(outputs, list) else [outputs])
                   if isinstance(t, dict) and "shape" in t]
        for index, (t, dims) in enumerate(zip(outputs, rule["outputs"])):
            if (fixed_cast or (op == "npu_moe_init_routing_v2" and index == 2)
                    or (op == "npu_moe_distribute_dispatch_v2" and index >= 3)):
                dims[:] = t["shape"]
                if t.get("tensor_id"):
                    fixed.add(t["tensor_id"])
                continue
            ref = symbols.get(t.get("tensor_id"))
            if ref and ref[0] < len(dims):
                dims[ref[0]] = ref[1]
                sources.add("dependency")
            if op == "index" and len(node["inputs"]) == 2 and parents:
                idx = node["inputs"][1]["tensor"]
                if dims[:len(idx["shape"])] == idx["shape"] and idx.get("tensor_id") in symbols:
                    axis, label = symbols[idx["tensor_id"]]
                    dims[axis] = label
                    sources.add("dependency")
            if not any(isinstance(d, str) for d in dims) and op not in (
                    "npu_moe_init_routing_v2", "npu_sparse_flash_mla", "npu_quant_lightning_indexer_v3"):
                axes = {_transfer(op, args, shape, i, t["shape"], batch) for shape, i in parents}
                axes.discard(None)
                if len(axes) == 1:
                    axis = axes.pop()
                    if 0 <= axis < len(dims) and dims[axis] and dims[axis] % batch == 0:
                        factor = dims[axis] // batch
                        dims[axis] = "B" if factor == 1 else f"{factor}B"
                        sources.add("dependency")
            remember(t, dims)
        if sources:
            rule["dependency"] = True
        rules[node["id"]] = rule
    # Triton receives distinct Python views of dispatcher temporaries. Only
    # infer a workspace axis for a fresh allocation with a shared row prefix.
    buffers = {}
    for node in nodes:
        t = node["output"]
        if node["op"] == "aten.empty.memory_format" and isinstance(t, dict) and t.get("storage_id"):
            buffers[alias(t)] = (node["id"], t)
    for launch in launches:
        rows = set()
        for t in launch.values():
            ref = symbols.get(t["tensor_id"]) or aliases.get(alias(t))
            if ref:
                symbols[t["tensor_id"]] = ref
                if ref[0] == 0 and len(t["shape"]) > 1:
                    rows.add((t["shape"][0], ref))
        if len(rows) == 1:
            n, label = rows.pop()
            for t in launch.values():
                if t["shape"] == [n] and alias(t) in buffers:
                    aliases[alias(t)] = label
                    symbols[t["tensor_id"]] = label
    for key, (ident, t) in buffers.items():
        if key in aliases:
            i, label = aliases[key]
            rules[ident]["outputs"][0][i] = label
            rules[ident]["dependency"] = True
            symbols[t["tensor_id"]] = (i, label)
    if query_len > 1:
        # The runner flattens scheduled tokens. Present their axes in request units.
        def scale(label):
            if not isinstance(label, str):
                return label
            factor, _, suffix = label.partition("B")
            return f"{int(factor or 1) * query_len}B{suffix}"

        for rule in rules.values():
            for shape in rule["inputs"] + rule["outputs"]:
                shape[:] = [scale(label) for label in shape]
        # Sparse attention flattens Q but still takes one block table row
        # per request and B+1 offsets. Use argument roles, not dimension matches.
        for node in nodes:
            if not node["op"].endswith((".npu_sparse_flash_mla.default",
                                         ".npu_quant_lightning_indexer_v3.default")):
                continue
            for name, value in node.get("kwargs", {}).items():
                if not isinstance(value, dict) or "edge" not in value:
                    continue
                dims = rules[node["id"]]["inputs"][value["edge"]]
                if name.startswith("cu_seqlens_") and dims == [requests + 1]:
                    dims[0] = "B+1"
                elif (name.endswith("block_table") or name.startswith(("seqused_", "cmp_residual_"))) and dims and dims[0] == requests:
                    dims[0] = "B"
        for key, (axis, label) in symbols.items():
            symbols[key] = axis, scale(label)
    return rules
