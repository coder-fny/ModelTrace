"""Capture real Triton launches as effectful graph nodes, without executing them twice."""
import hashlib
import torch
from model_trace.graph.execution import encode, unknown
from model_trace.recording.triton_ir import analyze


def record(rec, kernel, index, stack, params, options, grid):
    fn = kernel.fn
    path = fn.__module__ + "." + fn.__name__
    op = "triton." + path
    name = "triton" + str(index)
    missing, inputs, deps, writes, values, decl = [], [], [], [], [], []
    registry = getattr(rec, "allocations", None)
    pointers, relocation = registry.resolve(params) if registry else ({}, {"tables": {}})
    indirect = relocation["tables"]
    ctx = dict(source="triton", kernel=path, grid=grid, options=encode(options, "options", missing),
               parameters=list(params), constexpr=[kernel.arg_names[i] for i in kernel.constexprs],
               source_sha256=hashlib.sha256(kernel.src.encode()).hexdigest(), tables={})

    if indirect:
        ctx["relocation"] = relocation

    def add(arg, value, pointer=False):
        def edge(t, location):
            meta = rec.ids.metadata(t, missing, location)
            tid, sid = meta["tensor_id"], meta["storage_id"]
            if tid not in rec.producer:
                rec.producer[tid] = tid
                rec.graph_nodes.append(dict(id=tid, kind="placeholder", op=tid, inputs=[], weights=[],
                                            deps=[], output=meta, origin="triton", missing=[]))
            source = rec.producer[tid]
            deps.append(source)
            if sid in rec.last_write:
                deps.append(rec.last_write[sid])
            n = len(inputs)
            item = dict(id=source, tensor=meta, device_type=t.device.type)
            inputs.append(item)
            if not pointer and getattr(rec, "controls", None):
                rec.controls.observe(item, t, None)
            return dict(edge=n)
        values.append(encode(value, arg, missing, edge))
        decl.append(dict(name=arg, type="Tensor" if isinstance(value, torch.Tensor) else type(value).__name__,
                         kwarg_only=False, has_default=False))

    for arg, value in params.items():
        add(arg, value, arg in indirect)
    for arg, tensors in pointers.items():
        ctx["tables"][arg] = len(values)
        add("targets_" + arg, tensors)
    schema_ref = op + "#" + ",".join(ctx["tables"])
    rec.schemas[schema_ref] = dict(op=op, arguments=decl, returns=[], missing=[])
    node = dict(id=name, kind="call_function", op=op, origin="triton", launch_id=index,
                inputs=inputs, weights=[], deps=list(dict.fromkeys(deps)), output=None, missing=missing,
                call=dict(schema_ref=schema_ref, args=values, kwargs={}, writes=writes, returns=None),
                python_stack_id=stack, op_context=ctx)
    if rec.modules:
        node["module"] = rec.modules[-1]
    if rec.layer.startswith("Layer "):
        node["layer"] = int(rec.layer.split()[1])
    rec.graph_nodes.append(node)
    return node


def finish(rec, node, compiled):
    """Bind the compiled specialization's address paths before the next dispatch."""
    ir = getattr(compiled, "asm", {}).get("ttir")
    ctx, call, missing = node["op_context"], node["call"], node["missing"]
    if not isinstance(ir, str):
        if getattr(rec, "controls", None):
            rec.controls.invalidate()
        unknown(missing, "call.writes", "ttir_unavailable")
        return
    effects = analyze(ir, tuple(ctx["parameters"]))
    if not hasattr(rec, "triton_ir"):
        rec.triton_ir = {}
    rec.triton_ir[effects["sha256"]] = ir
    ctx["ttir"] = effects
    if effects["errors"]:
        unknown(missing, "call.writes", "incomplete_ttir")
    args = dict(zip(ctx["parameters"], call["args"]))
    reads, writes = set(), set()
    for access in effects["accesses"]:
        arg, depth, mode = access["arg"], access["depth"], access["mode"]
        if depth == 0:
            refs = [args[arg]]
        elif depth == 1 and arg in ctx["tables"]:
            refs = call["args"][ctx["tables"][arg]]["items"]
        elif (depth == 1 and mode == "r"
              and arg in ctx.get("relocation", {}).get("tables", {})):
            if arg not in ctx.setdefault("external_reads", []):
                ctx["external_reads"].append(arg)
            continue
        else:
            unknown(missing, "pointers." + arg, "unresolved_ttir_target")
            # A previously unseen table may have looked like ordinary int64 control
            # data before compilation. Never export its process-local addresses.
            ref = args[arg]
            if getattr(rec, "controls", None) and isinstance(ref, dict) and "edge" in ref:
                edge = node["inputs"][ref["edge"]]
                pending = rec.controls.pending
                pending[:] = [pair for pair in pending if pair[0] is not edge]
            continue
        for ref in refs:
            if not isinstance(ref, dict) or "edge" not in ref:
                unknown(missing, "pointers." + arg, "missing_tensor")
                continue
            if "r" in mode:
                reads.add(ref["edge"])
            if "w" in mode:
                writes.add(ref["edge"])
    if missing and getattr(rec, "controls", None):
        rec.controls.invalidate()
    call["reads"] = [dict(edge=i) for i in sorted(reads)]
    # The first launch gives us the specialization. Drop speculative copies
    # of write-only buffers, but retain any input read through an alias.
    if not missing and getattr(rec, "controls", None):
        read_storage = {node["inputs"][i]["tensor"].get("storage_id") for i in reads}
        for i in writes - reads:
            edge = node["inputs"][i]
            storage = edge["tensor"].get("storage_id")
            if storage is not None and storage not in read_storage:
                rec.controls.discard_output(edge)
    for i in sorted(writes):
        call["writes"].append(dict(edge=i))
        sid = node["inputs"][i]["tensor"]["storage_id"]
        if sid is not None:
            rec.last_write[sid] = node["id"]
