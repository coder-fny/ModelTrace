"""Logical tensor shapes at the launch boundary of Qwen2 decode kernels."""
import re


def launch_inputs(event):
    dims = event.get("args", {}).get("Input Dims", "")
    return [[int(x) for x in part.split(",")] for part in dims.split(";")
            if re.fullmatch(r"\s*\d+(?:,\s*\d+)*\s*", part)]


def symbolic(task, batch):
    """Mark axes by operator semantics. Never substitute by dimension equality alone."""
    name, shapes = task["launch"], task["inputs"]
    axes = {
        "aten::embedding": [1], "npu::npu_rms_norm": [0], "aten::addmm": [1],
        "aten::copy_": [0, 1], "vllm::npu_rotary_embedding": [0, 1, 2],
        "npu::npu_scatter_pa_kv_cache": [0, 1, 4],
        "npu::npu_fused_infer_attention_score": [0, 3],
        "aten::matmul": [0], "_C_ascend::npu_add_rms_norm_bias": [0, 1],
        "npu::npu_swiglu": [0],
    }.get(name)
    if axes is None or any(i >= len(shapes) or shapes[i][0] != batch for i in axes):
        return None
    args = [s.copy() for s in shapes]
    for i in axes:
        args[i][0] = "B"
    if name in ("npu::npu_scatter_pa_kv_cache", "npu::npu_fused_infer_attention_score"):
        table = name.endswith("score")
        pages = shapes[3][1] if table else shapes[2][0] // batch
        for i in ([1, 2] if table else [2, 3]):
            if shapes[i][0] != pages * batch:
                return None
            args[i][0] = "B" if pages == 1 else f"{pages}B"
    if name == "aten::embedding":
        outs = [["B", args[0][1]]]
    elif name in ("aten::addmm", "aten::matmul"):
        outs = [["B", args[-1][-1]]]
    elif name == "vllm::npu_rotary_embedding":
        outs = args[1:3]
    elif name == "npu::npu_scatter_pa_kv_cache":
        outs = args[2:4]
    elif name == "npu::npu_swiglu":
        outs = [["B", args[0][-1] // 2]]
    elif name == "npu::npu_rms_norm":
        outs = [args[0], ["B", 1]]
    elif name == "_C_ascend::npu_add_rms_norm_bias":
        outs = [args[0], ["B", 1], args[0]]
    else:
        outs = args[:1]
    return dict(inputs=args, outputs=outs)


def project(shapes, batch):
    def resolve(x):
        if not isinstance(x, str):
            return x
        if x == "B+1":
            return batch + 1
        factor, _, divisor = x.partition("B")
        if divisor == "+1":
            return int(factor or 1) * batch + 1
        value, remainder = divmod(int(factor or 1) * batch, int(divisor.lstrip("/") or 1))
        if remainder:
            raise ValueError("Batch does not divide evenly into sequence shards")
        return value
    return [[resolve(x) for x in shape] for shape in shapes]


def flash_shapes(node, batch, topk=6):
    """Logical dispatch boundary of a Flash device task, including list-valued GMM."""
    op = node.get("op", "").split(".")
    if len(op) != 3:
        return None
    name = op[1]
    inputs = [e["tensor"]["shape"].copy() for e in node["inputs"]]
    out = node["output"]
    outputs = [v["shape"].copy() for v in (out if isinstance(out, list) else [out]) if v]
    if name in ("npu_sparse_flash_mla", "npu_quant_lightning_indexer_v3",
                "pool", "npu_scatter_nd_update_sk", "inplace_partial_rotary_mul",
                "quantize_query", "sort_indices", "npu_dynamic_quant", "mul", "_to_copy", "neg"):
        # Paged planes have pages-per-request * B rows. Plans and sinks are fixed.
        end = {"npu_sparse_flash_mla": -2, "npu_quant_lightning_indexer_v3": -1}.get(name)
        for i, shape in enumerate(inputs[:end]):
            if name == "pool" and i == 3:
                shape[1] = "B"
            elif name == "pool" and i == 2:
                shape[0] = "B+1"
            elif len(shape) == 1 and shape[0] == batch+1:
                shape[0] = "B+1"
            elif shape and shape[0] and shape[0] % batch == 0:
                shape[0] = "B" if shape[0] == batch else f"{shape[0]//batch}B"
        for shape in outputs:
            if shape and shape[0] == batch:
                shape[0] = "B"
        if name == "pool":
            outputs = [inputs[2], inputs[4]]
        elif name in ("npu_scatter_nd_update_sk", "inplace_partial_rotary_mul"):
            outputs = inputs[:1]
        return dict(inputs=inputs, outputs=outputs)
    axis = int(name in ("npu_hc_post", "mean"))
    out_axis = int(name == "npu_hc_post")
    if name in ("npu_hc_post", "add"):
        dynamic = inputs
    elif name == "npu_hc_pre_v3":
        dynamic = inputs[:1] + inputs[4:]
    elif name in ("matmul", "npu_rms_norm", "npu_grouped_matmul", "npu_swiglu",
                  "topk", "repeat", "mean"):
        dynamic = inputs[:1]
    else:
        return None
    for tensors, dim in ((dynamic, axis), (outputs, out_axis)):
        for shape in tensors:
            if len(shape) <= dim or shape[dim] not in (batch, topk*batch):
                return None
            shape[dim] = "B" if shape[dim] == batch else f"{topk}B"
    return dict(inputs=inputs, outputs=outputs)


def runner_shapes(node, batch, topk, sp=1, dp=1):
    """Preserve dispatcher operand order, including linear weights and KV capacity."""
    op = node["op"].split(".")[1]
    inputs = [e["tensor"]["shape"].copy() for e in node["inputs"]]
    out = node["output"]
    outputs = [v["shape"].copy() for v in (out if isinstance(out, list) else [out])
               if isinstance(v, dict) and "shape" in v]
    if not inputs and not outputs:
        return None

    path = node.get("module", "").split(".")
    shard = sp > 1 and ("mlp" in path or path[-1].endswith("norm")) and "shared_expert" not in path
    local = batch // sp if shard else batch

    gathered = dp > 1 and "experts" in path
    if gathered and op in ("npu_moe_gating_top_k", "npu_moe_init_routing_v2", "npu_grouped_matmul",
                           "npu_swiglu", "npu_moe_token_unpermute", "abs"):
        local = batch * dp

    def mark(values, axis=0, copies=False):
        for dims in values:
            if len(dims) <= axis:
                continue
            if dims[axis] == local:
                dims[axis] = f"{dp}B" if local > batch else f"B/{sp}" if local < batch else "B"
            elif copies and dims[axis] == local * topk:
                from fractions import Fraction
                scale = Fraction(local * topk, batch)
                dims[axis] = (str(scale.numerator) if scale.numerator != 1 else "") + "B"
                if scale.denominator != 1:
                    dims[axis] += f"/{scale.denominator}"

    ctx = node.get("op_context") or {}
    if op in ("npu_moe_distribute_dispatch_v2", "npu_moe_distribute_combine_v2"):
        mask = node.get("kwargs", {}).get("x_active_mask")
        if isinstance(mask, dict) and "edge" in mask:
            mark([inputs[mask["edge"]]])
    if ctx.get("collective") in ("AllGather", "ReduceScatter") and ctx["group"] in ("ep", "dp"):
        for shape in inputs[:1] + outputs:
            if shape and shape[0] == batch * dp:
                shape[0] = f"{dp}B"
            elif shape and shape[0] == batch:
                shape[0] = "B"
    elif op == "npu_moe_distribute_dispatch_v2":
        mark(inputs[:2])
        if not node.get("kwargs", {}).get("global_bs"):
            for shape in outputs[:3]:
                if shape and shape[0] and shape[0] % batch == 0:
                    shape[0] = f"{shape[0] // batch}B"
    elif op == "npu_moe_distribute_combine_v2":
        mark(inputs[1:2] + inputs[4:5] + outputs)
    elif node.get("force_eplb"):
        # Ascend constructs one cached ID per expanded token in the routing table.
        local = batch * dp
        mark(inputs + outputs, copies=True)
    elif gathered and op in ("cat", "maybe_all_gather_and_maybe_unpad", "maybe_pad_and_reduce"):
        for dims in inputs + outputs:
            if dims and dims[0] == batch * dp:
                dims[0] = f"{dp}B"
            elif dims and dims[0] == local:
                dims[0] = f"B/{sp}" if shard else "B"
    elif sp > 1 and op in ("all_gather", "reduce_scatter", "ascend_sp_reduce_scatter_impl",
                          "sequence_parallel_chunk_impl"):
        for dims in inputs[:1] + outputs:
            if dims and dims[0] in (batch, batch // sp):
                dims[0] = "B" if dims[0] == batch else f"B/{sp}"
    elif op in ("lift_fresh", "detach_", "view_as") and "experts" in path and inputs and inputs[0] == [local * topk]:
        # Flattened expert IDs produced by the virtual dispatch boundary.
        mark(inputs + outputs, copies=True)
    elif shard and op == "view" and inputs == outputs:
        mark(inputs + outputs)
    elif node.get("mla_prefill") and op == "empty" and outputs:
        # Native MLA prefill allocates TND output and head-major LSE scratch.
        mark(outputs, axis=1 if len(outputs[0]) == 2 else 0)
    elif "mla_attn" in path and op in ("contiguous", "zeros", "expand", "slice"):
        mark(inputs + outputs)
    elif op in ("npu_fused_infer_attention_score_v2", "npu_fused_infer_attention_score"):
        mark(inputs[:1] + outputs)
        table = node.get("kwargs", {}).get("block_table", {})
        if isinstance(table, dict) and "edge" in table:
            mark([inputs[table["edge"]]])
    elif op in ("npu_gemma_rms_norm", "npu_add_rms_norm", "npu_moe_gating_top_k"):
        mark(inputs[:2 if op == "npu_add_rms_norm" else 1] + outputs)
    elif op in ("unquantized_gemm", "linear", "mm", "matmul", "npu_transpose_batchmatmul",
              "npu_rms_norm", "npu_clipped_swiglu", "npu_hc_pre_v3"):
        mark(inputs[:1])
        mark(outputs)
    elif op in ("npu_grouped_matmul", "npu_swiglu", "abs", "clamp_"):
        mark(inputs[:1] + outputs, copies=True)
    elif op == "npu_moe_init_routing_v2":
        mark(inputs[:2])
        mark(outputs[:2] + outputs[3:], copies=True)
    elif op == "npu_moe_token_unpermute":
        mark(inputs[:2], copies=True)
        mark(inputs[2:3] + outputs)
    elif op == "moe_gating_top_k_hash":
        mark(inputs[:1] + inputs[2:3] + outputs)
    elif op == "npu_hc_post":
        mark(inputs + outputs, axis=1)
    elif op == "npu_quant_lightning_indexer_v3":
        active = inputs[:1] + inputs[2:4] + [s for s in inputs[5:] if s != [1024]]
        mark(active + outputs)
        for dims in active:
            if dims == [batch + 1]:
                dims[0] = "B+1"
    elif op == "npu_sparse_flash_mla":
        # Cache planes have four axes. Their capacity comes from the planner.
        active = [s for s in inputs[:-2] if len(s) != 4]
        mark(active + outputs)
        for dims in active:
            if dims == [batch + 1]:
                dims[0] = "B+1"
    elif op == "npu_scatter_nd_update_sk":
        mark(inputs[1:])
        outputs = inputs[:1]
    elif op == "inplace_partial_rotary_mul":
        mark(inputs)
        outputs = inputs[:1]
    elif op in ("index", "embedding"):
        mark(inputs[1:] + outputs)
    elif op in ("copy_", "to", "_to_copy", "zero_", "fill_") and node["layer"].startswith("Layer "):
        mark(inputs + outputs)
    elif op in ("mul", "add", "ne", "npu_dynamic_quant"):
        mark(inputs + outputs)
    return dict(inputs=inputs, outputs=outputs)


def device_case(case):
    from model_trace.graph.modules import module_roles, scoped_role
    if case.get("runner"):
        from model_trace.graph.symbols import propagate
        axes = {}
        rules = propagate(case["nodes"], case["tokens"], case.get("topk", 1),
                          case.get("batch_inputs", ()), tensor_axes=axes, sp=case.get("parallel", {}).get("sp", 1),
                          dp=case["parallel"]["dp"] if case.get("native_routing") and case.get("virtual_ep") else 1,
                          query_len=case.get("query_len", 1), launches=case.get("triton_launches", ()))
    roles = module_roles(case["nodes"], case.get("topk", 1) > 1)
    tasks = []
    for i, t in enumerate(case["tasks"]):
        node = case["nodes"][t["parent"]] if t["parent"] is not None else {}
        name = t["name"]
        rule = symbolic(t, case.get("tokens", 1))
        if case.get("runner"):
            # A surrounding model call may carry unrelated input dimensions.
            rule = rules.get(t["parent"])
            if not node:
                t = dict(t, inputs=[])
        elif not case.get("flash_replay") and not case.get("flash_ep64") and node:
            local = flash_shapes(node, case.get("tokens", 1), case.get("topk", 1))
            if local is not None:
                rule = local
        if (case.get("runner") or case.get("sparse")) and name in ("EVENT WAIT", "EVENT RECORD", "PROFILING_ENABLE", "PROFILING_DISABLE"):
            continue
        label = name.removeprefix("aclnn").split("_")[0] or name
        if "Matmul" in name or "Addmm" in name:
            label = next((k for k in ("qkv", "o_proj", "gate_up", "down")
                          if any(k in w for w in node.get("weights", []))), label)
        if case.get("flash_replay", case.get("flash_ep64")):
            rule = flash_shapes(node, case["tokens"])
            if "Matmul" in name and node.get("weights"):
                label = node["weights"][0].split(".")[-1]
        if case.get("sparse") and node:
            op = node["op"].split(".")[1]
            label = {"pool": "C2 Pool", "npu_quant_lightning_indexer_v3": "Indexer",
                     "quantize_query": "Q Quant", "sort_indices": "Idx Sort",
                     "inplace_partial_rotary_mul": "RoPE", "npu_scatter_nd_update_sk": "KV Write",
                     "npu_dynamic_quant": "K Quant"}.get(op, label)
            if op == "npu_sparse_flash_mla":
                sizes = len(node["inputs"])
                label = "SWA" if sizes == 7 else "MLA C2" if sizes == 12 else "MLA C1"
            if label == "weight":
                label = node["weights"][0].split(".")[-2]
        scope = t.get("scope", {})
        operands = {}
        if "launch_id" in scope and case.get("runner"):
            for arg, meta in case["triton_launches"][scope["launch_id"]].items():
                shape = list(meta["shape"])
                axis = axes.get(meta["tensor_id"])
                if axis and axis[0] < len(shape):
                    shape[axis[0]] = axis[1]
                if launch := scope.get("MTTriton"):
                    if launch.endswith(".sfa_dcp_merge._fused_merge_kernel"):
                        dim = 1 if arg in ("out_ptr", "lse_ptr") else 0
                        if arg in ("out_ptr", "lse_ptr", "result_ptr") and shape[dim] == case["tokens"]:
                            shape[dim] = "B"
                    if launch.endswith(".sfa_dcp_exchange._pack_token_peer") and arg == "output_words_ptr":
                        if shape[0] == case["tokens"]:
                            shape[0] = "B"
                operands[arg] = shape
        stack_id = node.get("python_stack_id")
        stack_source = "dispatcher"
        if "launch_id" in scope and case.get("triton_stack_ids"):
            stack_id = case["triton_stack_ids"][scope["launch_id"]]
            stack_source = "triton"
        stack = case["python_stacks"][stack_id] if stack_id is not None else None
        fallback = roles.get(t["parent"])
        path = scope.get("MTModule", node.get("module", ""))
        if fallback == "MoE" and ".mlp" in path:
            mlp = path.split(".mlp", 1)[0] + ".mlp"
            if case.get("module_roles", {}).get(mlp) == "MLP":
                fallback = "MLP"
        if fallback not in ("Norm", "Embedding", "mHC", "Indexer", "Compressor", "Linear Attention", "MoE"):
            fallback = case.get("module_roles", {}).get(path, fallback)
        role = scoped_role(scope, name, fallback, case.get("topk", 1) > 1)
        triton = case.get("triton_nodes", {}).get(scope.get("launch_id"), {})
        call = triton or case.get("calls", {}).get(t["parent"]) or case.get(
            "native_nodes", {}).get(scope.get("MTEntry"), {})
        if call.get("origin") == "native":
            node = call
            label = call["op"].rsplit(".", 1)[-1]
            if "layer" in call:
                scope = dict(scope, MTLayer=f"Layer {call['layer']}")
            stack = case["python_stacks"][call["python_stack_id"]]
            stack_source = "native"
            t = dict(t, inputs=[item["tensor"]["shape"] for item in call["inputs"]])
        tasks.append(dict(index=len(tasks), device_row=t.get("device_row"),
                          call=call, case_id=case.get("case_ids", {}).get(call.get("id")), name=name, ts=t["ts"], dur=t["dur"],
                          composite_path=(triton or node).get("composite_path"),
                          triton_node=triton.get("id"), triton_context=triton.get("op_context"),
                          op_context=node.get("op_context"),
                          python_stack=stack, stack_source=stack_source, dispatch_id=t["parent"], module=role, scope=scope, operands=operands, op=triton.get("op", node.get("op") or scope.get("composite_op")), label=label, stream=t["stream"], kind=t["kind"],
                          layer=scope.get("MTLayer", node.get("layer", "NPU")), inputs=t["inputs"],
                          copy="COPY" in name.upper() or "MEMCPY" in name.upper(),
                          rule=rule))
    return dict(model=case.get("model"), native_routing=case.get("native_routing", False),
                virtual_ep=case.get("virtual_ep", False), parallel=case.get("parallel", {}), device=case.get("device"), tokens=case.get("tokens", 1),
                context=case.get("context"), dtype=case.get("dtype", "FP16"),
                flash=case.get("flash_replay", case.get("flash_ep64", False)), sparse=case.get("sparse", False), tasks=tasks)


def device_trace(case):
    """Perfetto-compatible ordinal trace, with no host tracks or real timestamps."""
    events = [dict(ph="M", pid=1, tid=1, name="thread_name",
                   args=dict(name="NPU · task order only"))]
    for i, t in enumerate(case["tasks"]):
        events.append(dict(ph="X", pid=1, tid=1, cat="NPU", name=t["name"],
                           ts=i, dur=1, args=dict(t, batch=case["tokens"])))
    return {"traceEvents": events, "timing": "Ordinal only, equal width per device task"}
