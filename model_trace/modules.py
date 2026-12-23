"""Group dispatch calls by their model role, including functional submodules."""


def module_roles(nodes, moe=False):
    roles = {}
    casts = set()
    for i, node in enumerate(nodes):
        path = node.get("module", "").split(".")
        op = node["op"].partition(".")[2].partition(".")[0]
        inputs = [edge.get("source") for edge in node.get("inputs", [])]
        if op == "_to_copy":
            casts.add(i)
        if "indexer" in path or op in ("quantize_query", "sort_indices", "npu_quant_lightning_indexer_v3"):
            role = "Indexer"
        elif "compressor" in path or node["op"] == "flash_trace.pool.default":
            role = "Compressor"
            if inputs and inputs[0] in casts:
                roles[inputs[0]] = role
        elif op.startswith("npu_hc_"):
            role = "mHC"
        elif "mlp" in path or "experts" in path:
            role = "MoE" if moe or "experts" in path else "MLP"
        elif "self_attn" in path or "attention" in op:
            role = "Attention"
            # Functional calls inherit the outer attention path. Follow the data
            # through views and casts, using the update operand for cache writes.
            if inputs and op in ("view", "squeeze", "unsqueeze", "_to_copy", "mul",
                                 "inplace_partial_rotary_mul", "npu_dynamic_quant",
                                 "npu_scatter_nd_update_sk"):
                source = inputs[-1] if op == "npu_scatter_nd_update_sk" else inputs[0]
                if roles.get(source) in ("Indexer", "Compressor"):
                    role = roles[source]
        elif "norm" in op:
            role = "Norm"
        elif op == "embedding":
            role = "Embedding"
        else:
            role = path[-1] or "Other"
        roles[i] = role
    return roles
