"""Tensor boundary snapshots for opt-in trusted native launches."""
import dis
import hashlib
import inspect
import re
import zlib

import torch

from model_trace.recording.dispatch import tensors
from model_trace.graph.execution import encode, return_tree


def snapshot(value, folder=None):
    # Keep the byte representation of packed FP4/FP8 and strided views.
    data = value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
    digest = hashlib.sha256(data).hexdigest()
    if folder is not None:
        target = folder / digest
        if not target.exists():
            target.write_bytes(zlib.compress(data, 1))
    return digest


def arguments(frame, fn):
    local = frame.f_locals
    pos, kw, names = [], {}, []
    for name, param in inspect.signature(fn, follow_wrapped=False).parameters.items():
        value = local[name]
        if param.kind == param.VAR_POSITIONAL:
            pos.extend(value)
            names.extend(f"{name}_{i}" for i in range(len(value)))
        elif param.kind == param.VAR_KEYWORD:
            kw.update(value)
        elif param.kind == param.KEYWORD_ONLY:
            kw[name] = value
        else:
            pos.append(value)
            names.append(name)
    return pos, kw, names


def begin(rec, frame, path, index, folder):
    fn = frame.f_globals[frame.f_code.co_name]
    pos, kw, names = arguments(frame, fn)
    missing, inputs, deps, refs, formats = [], [], [], [], {}
    op = "native." + path
    decl = [dict(name=name, kwarg_only=i >= len(names), has_default=False, type="Any")
            for i, name in enumerate(names + list(kw))]
    ref = op + "#" + ",".join(names + list(kw))
    rec.schemas[ref] = dict(op=op, arguments=decl, returns=[], missing=[])

    def edge(t, location):
        meta = rec.ids.metadata(t, missing, location)
        tid, sid = meta["tensor_id"], meta["storage_id"]
        if tid not in rec.producer:
            rec.producer[tid] = tid
            rec.graph_nodes.append(dict(id=tid, kind="placeholder", op=tid, origin="native",
                                        inputs=[], weights=[], deps=[], output=meta, missing=[]))
        source = rec.producer[tid]
        deps.append(source)
        if sid in rec.last_write:
            deps.append(rec.last_write[sid])
        if t.device.type == "npu":
            import torch_npu
            formats[str(len(inputs))] = int(torch_npu.get_npu_format(t))
        inputs.append(dict(id=source, tensor=meta, device_type=t.device.type))
        if folder is not None:
            inputs[-1]["control_id"] = snapshot(t, folder)
        refs.append(t)
        return dict(edge=len(inputs)-1)

    # Capture direct metadata attribute reads without serializing an arbitrary
    # Python object or invoking its constructor in the replay process.
    def argument(v, name):
        if type(v).__module__.startswith(("vllm.", "vllm_ascend.")) and not isinstance(v, (list, tuple, dict)):
            code = list(dis.get_instructions(fn))
            fields = sorted({b.argval for a, b in zip(code, code[1:])
                             if a.opname == "LOAD_FAST" and a.argval == name and b.opname == "LOAD_ATTR"
                             and not b.argval.startswith("_")})
            if fields:
                attrs = {key: getattr(v, key) for key in fields}
                if not any(callable(item) for item in attrs.values()):
                    v = {"__model_trace_attributes__": attrs}
        return encode(v, name, missing, edge)

    args = [argument(v, name) for name, v in zip(names, pos)]
    kwargs = {k: argument(v, k) for k, v in kw.items()}
    ctx = dict(source="native", formats=formats, entry=path, parameters=names + list(kw),
               source_sha256=hashlib.sha256(inspect.getsource(fn).encode()).hexdigest())
    node = dict(id=f"native{index}", origin="native", kind="call_function", op=op,
                inputs=inputs, deps=list(dict.fromkeys(deps)), weights=[], missing=missing,
                op_context=ctx, python_stack_id=rec.stack_id(),
                call=dict(schema_ref=ref, args=args, kwargs=kwargs, writes=[],
                          reads=[dict(edge=i) for i in range(len(inputs))]))
    if rec.modules:
        node["module"] = rec.modules[-1]
    if rec.layer.startswith("Layer "):
        node["layer"] = int(rec.layer.split()[1])
    elif match := re.search(r"(?:^|[.])layers[.](\d+)[.]", node.get("module", "")):
        node["layer"] = int(match[1])
    return node, refs


def finish(rec, state, value, folder):
    node, refs = state
    missing, call, ctx = node["missing"], node["call"], node["op_context"]
    node["output"] = rec.ids.metadata(value, missing)
    call["returns"] = return_tree(value, missing)
    ctx["changed"] = {}
    if folder is None:
        ctx.update(input_mode="synthetic", mutation_tracking="unknown")
    for i, t in enumerate(refs if folder is not None else ()):
        item = node["inputs"][i]
        after = snapshot(t, folder)
        if after != item["control_id"]:
            call["writes"].append(dict(edge=i))
            ctx["changed"][str(i)] = after
            rec.last_write[item["tensor"]["storage_id"]] = node["id"]
    ctx["results"] = []
    for t in tensors(value):
        meta = rec.ids.metadata(t, missing)
        if folder is not None:
            ctx["results"].append(snapshot(t, folder))
        rec.producer[meta["tensor_id"]] = node["id"]
        rec.last_write[meta["storage_id"]] = node["id"]
    rec.graph_nodes.append(node)
