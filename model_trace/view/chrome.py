"""Chrome Trace Event export. Equal-width device tasks and logical communication calls, aligned layer, module and operator tracks."""
import json
from pathlib import Path
from model_trace.graph.device_shapes import project


def native_details(call):
    """Give viewers flat readable fields, also for out-parameter launches."""
    ctx = call["op_context"]
    def describe(t):
        return f"{t['tensor_id']} {t['dtype']} {t['shape']} stride={t['stride']}"

    def outputs(tree):
        if isinstance(tree, dict) and "tensor_id" in tree:
            yield describe(tree)
        elif isinstance(tree, (dict, list)):
            for child in tree.values() if isinstance(tree, dict) else tree:
                yield from outputs(child)

    args = call["call"]
    changed = {w["edge"] for w in args["writes"]}
    inputs = [describe(i["tensor"]) for i in call["inputs"]]
    writes = [inputs[i] for i in sorted(changed)]
    bound = dict(zip(ctx["parameters"], args["args"]))
    bound.update(args["kwargs"])
    values = {}
    for name, v in bound.items():
        if isinstance(v, dict) and "edge" in v:
            v = inputs[v["edge"]]
        values[name] = v
    return dict(native_inputs=inputs, native_outputs=writes + list(outputs(call["output"])),
                native_arguments=json.dumps(values, ensure_ascii=False),
                native_mutations=writes, native_dependencies=call["deps"],
                native_effects="conservative input reads, changed bytes and returned tensors")


def dimension(x):
    if not isinstance(x, str):
        return str(x)
    if x == "B+1":
        return "bs+1"
    factor, _, suffix = x.partition("B")
    return (factor + "*" if factor else "") + "bs" + suffix


def shapes(values):
    return " ".join("["+", ".join(map(dimension, dims))+"]" for dims in values)


# Explicit dispatcher identities, never inferred from adjacent operations.
FUSIONS = {
    "npu.npu_clipped_swiglu.default": "ClippedSwiGLU",
    "npu.npu_swiglu.default": "SwiGLU",
    "npu.npu_add_rms_norm.default": "AddRMSNorm",
    "npu.npu_add_rms_norm_quant.default": "AddRMSNormQuant",
    "npu.npu_fused_infer_attention_score.default": "FusedInferAttentionScore",
    "npu.npu_fused_infer_attention_score_v2.default": "FusedInferAttentionScoreV2",
    "_C_ascend.npu_sparse_flash_mla.default": "SparseFlashMLA",
}


def logical_steps(tasks):
    """One slot per intercepted collective, even when it launched several local kernels."""
    grouped = {}
    result = []
    for task in tasks:
        ctx = task.get("op_context") or {}
        if not ctx.get("collective") or ctx.get("source") != "simulated":
            result.append(task)
            continue
        ident = task["dispatch_id"]
        if ident is None:
            raise ValueError("Simulated collective without dispatch identity")
        if ident not in grouped:
            grouped[ident] = dict(task, simulation_kernels=[])
            result.append(grouped[ident])
        grouped[ident]["simulation_kernels"].append(task["name"])
    return result


def profile(cases, *, collapse=True):
    events = []
    for pid, case in enumerate(cases, 1):
        tasks = logical_steps(case["tasks"]) if collapse else case["tasks"]
        batch = case["tokens"]
        parallel = case.get("parallel", {})
        title = f'{case.get("model")} | bs={batch} | ctx={case.get("context")}'
        if parallel:
            title += " | " + " ".join(f"{k.upper()}={v}" for k,v in parallel.items())
        if parallel.get("tp", 1) > 1:
            title += " | simulated TP · replicated collectives"
        if "dcp" in parallel:
            title += " | native DCP · simulated communication · dummy weights"
        elif "local_context" in parallel:
            title += " | local KV history only · replicated query"
        if case.get("virtual_ep"):
            title += " | simulated EP · dummy weights" if case.get("native_routing") or parallel.get("pod") else (
                " | simulated EP · balanced routing · dummy weights")
        events.append(dict(ph="M", pid=pid, tid=0, name="process_name", args=dict(name=title)))
        for tid, label in ((1, "Layers"), (2, "Modules"), (4, "Operators"), (3, "Kernels")):
            events.append(dict(ph="M", pid=pid, tid=tid, name="thread_name",
                               args=dict(name=label)))
            events.append(dict(ph="M", pid=pid, tid=tid, name="thread_sort_index",
                               args=dict(sort_index={3: 4, 4: 3}.get(tid, tid))))
        span = module_span = operator = previous = None
        for order, task in enumerate(tasks):
            stream = task["stream"]
            layer = task["layer"]
            # Preserve launch order even if a layer reappears on another stream.
            if span is None or span["name"] != layer:
                span = dict(ph="X", pid=pid, tid=1, cat="Layer", name=layer, ts=order, dur=0)
                events.append(span)
                module_span = None
            span["dur"] += 1
            module = task["module"]
            if module_span is None or module_span["name"] != module:
                module_span = dict(ph="X", pid=pid, tid=2, cat="Module", name=module,
                                   ts=order, dur=0, args=dict(layer=layer))
                events.append(module_span)
            module_span["dur"] += 1
            rule = task["rule"]
            args = dict(bs=batch, order=order, layer=layer, module=module, kernel=task["name"],
                        operator=task["op"], stream=stream, dispatch_id=task["dispatch_id"],
                        context=case.get("context"), **parallel)
            context = task.get("op_context") or {}
            for key in ("phase", "group_rows", "q_lens", "kv_lens", "q_layout", "kv_layout", "global_kv_lens"):
                if key in context:
                    args[key] = context[key]
            if task.get("composite_path"):
                args["composite_path"] = task["composite_path"]
            if task.get("python_stack"):
                args["python_stack"] = task["python_stack"]
                args["stack_source"] = task["stack_source"]
            else:
                args["stack_source"] = "unavailable"
            if task.get("triton_node"):
                launch = task["triton_context"]
                args.update(graph_node=task["triton_node"], launch_id=task["scope"]["launch_id"],
                            grid=launch["grid"], constexpr=launch["constexpr"],
                            launch_options=launch["options"]["items"])
            if task.get("scope"):
                args["scope"] = task["scope"]
            scope = task.get("scope", {})
            if "composite_id" in scope:
                args.update(owner_kind="composite", composite_id=scope["composite_id"],
                            owner_module=scope.get("MTModule"), owner_link=scope.get("link", "async_npu"))
            elif not task.get("op") and scope.get("MTModule"):
                args.update(owner_kind="module", owner_module=scope["MTModule"],
                            owner_link=scope.get("link", "async_npu"))
            if task.get("scope", {}).get("MTCommunication"):
                args["communication"] = task["scope"]["MTCommunication"]
            if task.get("operands"):
                args["triton_operands"] = {k: shapes([v]) for k, v in task["operands"].items()}
            if rule:
                if rule.get("dependency"):
                    args["shape_inference"] = "tensor_dependency"
                args = dict(inputs=shapes(rule["inputs"]), outputs=shapes(rule["outputs"]), **args)
                for field in ("inputs", "outputs"):
                    args[field+"_actual"] = shapes(project(rule[field], batch))
            else:
                args.update(inputs_actual=shapes(task["inputs"]), shape_status="operands_only" if task.get("operands") else "unresolved")
            name = task["label"]
            if task["op"] == "npu.npu_grouped_matmul.default":
                name = {"up": "GMM Up", "down": "GMM Down"}.get(name, "GMM")
            category = "NPU"
            if "simulation_kernels" in task:
                category = "Simulated communication"
                name = f'{context["group"].upper()} {context["collective"]} [sim]'
                args.update(communication=name, simulated=True, communication_group=context["group"],
                            group_size=context["world_size"], group_rank=context["rank"],
                            assumption=context["assumption"], simulation_kernels=task["simulation_kernels"])
                args.pop("kernel")
            elif "communication" in args:
                name = args["communication"]
                category = "Simulated communication"
                args["simulated"] = True
            elif task["op"] in FUSIONS:
                category = "NPU fusion"
                name = FUSIONS[task["op"]]
                args["fusion"] = task["op"]
            call = task.get("call") or {}
            if call.get("origin") == "native":
                args.update(native_details(call))
                args.update(call.get('native_verification', {}))
                args.update(owner_kind="native", entry=call["op_context"]["entry"],
                            shape_status="native_arguments", writes=call["call"]["writes"])
            node = call.get("id", args.get("graph_node"))
            identity = node if node is not None else task["dispatch_id"]
            group = (identity, layer, module)
            if node is not None:
                args["graph_node"] = node
            if task.get("case_id"):
                args["case_id"] = task["case_id"]
            if identity is None or previous != group:
                details = dict(args, kernels=[])
                details.pop("kernel", None)
                if call:
                    details.update(tensor_inputs=call.get("inputs"), tensor_outputs=call.get("output"),
                                   call=call.get("call"), weights=call.get("weights"))
                display = task.get("op") or name
                if args.get("owner_kind") == "composite":
                    display = "[composite] " + display
                elif args.get("owner_kind") == "module":
                    display = "[module] " + args["owner_module"]
                operator = dict(ph="X", pid=pid, tid=4, cat="Operator",
                                name=display, ts=order, dur=0, args=details)
                events.append(operator)
            previous = group
            operator["dur"] += 1
            operator["args"]["kernels"].extend(args.get("simulation_kernels", [task["name"]]))
            if not args.get("simulated"):
                for field in ("inputs", "outputs", "inputs_actual", "outputs_actual",
                              "shape_status", "shape_inference", "triton_operands"):
                    args.pop(field, None)
                row = task.get("device_row")
                args["device"] = row
                args["shape_source"] = "kernel_details.csv" if row else "unavailable"
                if row:
                    args.update(inputs=row["input"], outputs=row["output"])
                if args.get("owner_kind") == "native" and row and row["input"] is None and row["output"] is None:
                    args.update(inputs=args["native_inputs"], outputs=args["native_outputs"],
                                shape_source="native Python call")
                if task.get("call"):
                    name = task["name"]
            events.append(dict(ph="X", pid=pid, tid=3, cat=category,
                               name=name, ts=order, dur=1, args=args))
    return dict(traceEvents=events, displayTimeUnit="ms",
                timing="Ordinal only. One step per device task or simulated collective. No measured latency.")


def write(output, cases):
    Path(output).write_text(json.dumps(profile(cases), ensure_ascii=False, allow_nan=False))


def multistream(cases):
    """Share three logical tracks above the minimum number of device lanes."""
    from collections import defaultdict
    from model_trace.device_graph import build_graph
    from model_trace.graph.device_shapes import device_case

    events = []
    for pid, raw in enumerate(cases, 1):
        graph = raw.get("device_graph") or build_graph(raw)
        case = device_case(raw)
        case["tasks"] = [t for t in case["tasks"] if t.get("device_row")]
        if not case["tasks"]:
            raise ValueError("Concurrent view requires device kernel details")
        flat = profile([case], collapse=False)["traceEvents"]
        title = next(e for e in flat if e["name"] == "process_name")
        events.append(dict(title, pid=pid))
        labels = ["Layers", "Modules", "Operators"]
        labels.extend(f"Kernel {i+1}" for i in range(graph["peak_concurrency"]))
        for tid, label in enumerate(labels, 1):
            events.extend([dict(ph="M", pid=pid, tid=tid, name="thread_name", args=dict(name=label)),
                           dict(ph="M", pid=pid, tid=tid, name="thread_sort_index", args=dict(sort_index=tid))])
        operators, kernels = {}, {}
        for e in flat:
            if e["ph"] != "X":
                continue
            if e["tid"] == 4:
                for slot in range(e["ts"], e["ts"] + e["dur"]):
                    operators[slot] = e
            if e["tid"] == 3:
                kernels[e["ts"]] = e
        columns = defaultdict(list)
        if len(graph["nodes"]) != len(kernels):
            raise ValueError("Kernel count differs from device graph")
        for n in graph["nodes"]:
            slot = int(n["id"][1:])
            kernel = kernels[slot]
            args = dict(kernel["args"], device_node=n["id"], physical_stream=n["stream"],
                        simulated=n["simulated"], device=n["device"], timing_source=graph["timing_source"])
            if args.get("kernel") != n["name"] or args.get("graph_node") != n["operator_id"]:
                raise ValueError("Device graph identity mismatch")
            if "io" in n:
                io = n["io"]
                args.update(inputs=io["input"], outputs=io["output"],
                            shape_source=io["evidence"]["source"],
                            profiler_inputs=n["device"]["input"], profiler_outputs=n["device"]["output"])
                if "ports" in io["evidence"]:
                    args["tensor_access"] = [f'{name} {p["mode"]} {p["shape"]}'
                                             for name, p in io["evidence"]["ports"].items()]
                else:
                    args["output_count"] = io["evidence"]["output_count"]
            name = ("[sim] " if n["simulated"] else "") + n["name"]
            # Keep the full symbol in args.kernel for exact profiler matching.
            if args.get("pod") == "W4A4":
                if name.startswith("_ZN13deep_gemm_pod8mega_moe"):
                    name = "POD MegaMoE W4A4"
                elif name.startswith("_ZN13deep_gemm_pod8mega_mhc"):
                    name = "POD MegaMHC"
            events.append(dict(kernel, pid=pid, tid=4+n["lane"], ts=n["step"], dur=n["width"],
                               name=name, args=args))
            for x in range(n["step"], n["step"] + n["width"]):
                columns[x].append((n["lane"], args, operators[slot]))
        # A slot can contain different modules or operators. Never attribute
        # the second lane's kernel to the first lane's operator.
        spans = {}
        for x, column in sorted(columns.items()):
            column.sort(key=lambda t: t[0])
            for tid, cat in enumerate(("Layer", "Module", "Operator"), 1):
                group = {}
                for _, args, op in column:
                    if tid == 3:
                        key = args.get("graph_node") or args["device_node"]
                        group[key] = (op["name"], op["args"])
                    else:
                        label = args["layer" if tid == 1 else "module"]
                        group[args["layer"], label] = (label, {})
                identity = frozenset(group)
                prev, span = spans.get(tid, (None, None))
                if prev == identity:
                    span["dur"] += 1
                    continue
                values = list(group.values())
                details = values[0][1] if len(values) == 1 else dict(concurrent=[a for _, a in values])
                span = dict(ph="X", pid=pid, tid=tid, ts=x, dur=1, cat=cat,
                            name=" ∥ ".join(label for label, _ in values), args=details)
                events.append(span)
                spans[tid] = identity, span
    return dict(traceEvents=events, displayTimeUnit="ms",
                timing="Compressed overlap groups. Width is not measured latency.")


def write_streams(output, cases):
    Path(output).write_text(json.dumps(multistream(cases), ensure_ascii=False, allow_nan=False))
