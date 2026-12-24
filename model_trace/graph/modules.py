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
        if any(part in ("linear_attn", "linear_attention") for part in path):
            role = "Linear Attention"
        elif "indexer" in path or op in ("quantize_query", "sort_indices", "npu_quant_lightning_indexer_v3"):
            role = "Indexer"
        elif "compressor" in path or node["op"] == "flash_trace.pool.default":
            role = "Compressor"
            if inputs and inputs[0] in casts:
                roles[inputs[0]] = role
        elif op.startswith("npu_hc_"):
            role = "mHC"
        elif any(k in path for k in ("mlp", "ffn", "feed_forward", "experts")):
            role = "MoE" if moe or "experts" in path else "MLP"
        elif any(k in path for k in ("attn", "self_attn", "attention", "self_attention")) or "attention" in op:
            role = "Attention"
            # Functional calls inherit the outer attention path. Follow the data
            # through views and casts, using the update operand for cache writes.
            if inputs and op in ("view", "squeeze", "unsqueeze", "_to_copy", "mul",
                                 "inplace_partial_rotary_mul", "npu_dynamic_quant",
                                 "npu_scatter_nd_update_sk"):
                source = inputs[-1] if op == "npu_scatter_nd_update_sk" else inputs[0]
                if roles.get(source) in ("Indexer", "Compressor"):
                    role = roles[source]
        elif op in ("ascend_sp_reduce_scatter_impl", "sequence_parallel_chunk_impl",
                    "all_gather", "reduce_scatter", "all_reduce"):
            role = "Communication"
        elif "norm" in op or path[-1].endswith("norm"):
            role = "Norm"
        elif op == "embedding":
            role = "Embedding"
        else:
            role = path[-1] or "Other"
        roles[i] = role
    return roles


def scoped_role(scope, kernel, fallback, moe):
    """Resolve functional submodules inside a measured module range."""
    path = scope.get("MTModule", "")
    launch = scope.get("MTTriton", "")
    if "mega_mhc" in kernel.lower():
        return "mHC"
    if "indexer" in launch or (".self_attn" in path and "indexer" in kernel.lower()):
        return "Indexer"
    if ".compressor." in launch or (".self_attn" in path and kernel in
                                     ("_pool_kernel", "_cache_update_kernel")):
        return "Compressor"
    if "engram" in launch:
        return "Engram"
    if fallback is not None:
        return fallback
    if path:
        return module_roles([dict(module=path, op="")], moe)[0]
    return "Other"
