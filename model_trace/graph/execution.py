"""Execution graph v1. All references are local to a run or to one call."""
import math
import operator
import re
from contextlib import ExitStack, contextmanager

import torch
import torch.fx.traceback as traceback


@contextmanager
def module_paths(model):
    """Attach the active module to the actual FX call, independent of profiling."""
    with ExitStack() as stack:
        if isinstance(model, torch.nn.Module) and hasattr(traceback, "annotate"):
            stack.enter_context(traceback.preserve_node_meta())
            active = []

            def enter(module, args, path):
                scope = traceback.annotate({"model_trace_path": path})
                scope.__enter__()
                active.append(scope)

            def leave(module, args, result):
                active.pop().__exit__(None, None, None)

            for name, child in model.named_modules():
                hook = child.register_forward_pre_hook(
                    lambda m, a, p=name or type(model).__name__: enter(m, a, p))
                stack.callback(hook.remove)
                stack.callback(child.register_forward_hook(leave, always_call=True).remove)
        yield


def unknown(missing, path, reason="not_captured"):
    missing.append(dict(path=path, reason=reason))
    return dict(kind="unknown", value=reason)


def encode(value, path, missing, edge=None):
    if isinstance(value, (torch.fx.Node, torch.Tensor)) and edge is not None:
        return edge(value, path)
    # vLLM wraps the captured layer name in a torch opaque PyObject.
    if (type(value).__module__ == "vllm.utils.torch_utils" and
            type(value).__name__ == "LayerName" and isinstance(value.value, str)):
        return value.value
    if isinstance(value, (tuple, list)):
        return dict(kind="tuple" if isinstance(value, tuple) else "list",
                    items=[encode(v, f"{path}[{i}]", missing, edge) for i, v in enumerate(value)])
    if isinstance(value, dict):
        return dict(kind="dict", items={str(k): encode(v, f"{path}.{k}", missing, edge)
                                       for k, v in value.items()})
    if value is None or type(value) in (str, bool, int) or (
            type(value) is float and math.isfinite(value)):
        return value
    for kind in ("dtype", "layout", "device", "memory_format"):
        if isinstance(value, getattr(torch, kind)):
            return dict(kind=kind, value=str(value).removeprefix("torch."))
    return unknown(missing, path)


def declaration(op, schema):
    missing = []

    def describe(arg):
        info = dict(name=arg.name, type=str(arg.real_type), kwarg_only=arg.kwarg_only,
                    has_default=arg.has_default_value())
        if info["has_default"]:
            info["default"] = encode(arg.default_value, f"schema.{arg.name}.default", missing)
        alias = arg.alias_info
        if alias:
            info["alias"] = dict(before=sorted(alias.before_set), after=sorted(alias.after_set),
                                 is_write=alias.is_write)
        return info

    return dict(op=op, declaration=str(schema), arguments=list(map(describe, schema.arguments)),
                returns=list(map(describe, schema.returns)), missing=missing)


def storage_of(t):
    if t.layout == torch.strided:
        try:
            return t.untyped_storage()
        except (NotImplementedError, RuntimeError):
            pass
    return None


class Identities:
    def __init__(self, *, weak=False):
        # Live NPU intermediates can be GiBs each. Preserve aliases while live,
        # but do not extend the lifetime of a layer's buffers during capture.
        from torch.utils.weak import WeakIdKeyDictionary
        mapping = WeakIdKeyDictionary if weak else dict
        self.tensors = mapping()
        self.storages = mapping()
        self.next_tensor = self.next_storage = 0

    def metadata(self, value, missing, path="output"):
        if isinstance(value, torch.Tensor):
            key = storage_of(value)
            if value not in self.tensors:
                self.tensors[value] = f"t{self.next_tensor}"
                self.next_tensor += 1
            meta = dict(shape=list(value.shape), dtype=str(value.dtype).removeprefix("torch."),
                        layout=str(value.layout).removeprefix("torch."),
                        tensor_id=self.tensors[value],
                        storage_id=None, stride=None, storage_offset=None)
            if key is not None:
                if key not in self.storages:
                    self.storages[key] = f"s{self.next_storage}"
                    self.next_storage += 1
                meta["storage_id"] = self.storages[key]
            if value.layout == torch.strided:
                meta.update(stride=list(value.stride()), storage_offset=value.storage_offset())
            for field in ("stride", "storage_offset", "storage_id"):
                if meta[field] is None:
                    unknown(missing, path+"."+field, "unsupported_layout" if
                            value.layout != torch.strided else "not_captured")
            return meta
        if isinstance(value, (tuple, list)):
            return [self.metadata(v, missing, f"{path}[{i}]") for i, v in enumerate(value)]
        if isinstance(value, dict):
            return {str(k): self.metadata(v, missing, f"{path}.{k}") for k, v in value.items()}
        return None


def return_tree(value, missing, path=()):
    if isinstance(value, torch.Tensor):
        return dict(kind="output", path=list(path))
    if isinstance(value, (tuple, list)):
        return dict(kind="tuple" if isinstance(value, tuple) else "list",
                    items=[return_tree(v, missing, path+(i,)) for i, v in enumerate(value)])
    if isinstance(value, dict):
        return dict(kind="dict", items={str(k): return_tree(v, missing, path+(str(k),))
                                       for k, v in value.items()})
    return encode(value, "call.returns"+str(list(path)), missing)


def record_call(node, row, schemas, value):
    op = row["op"]
    missing = row["missing"]
    schema = getattr(node.target, "_schema", None)
    if schema is None:
        unknown(missing, "call.schema_ref", "schema_unavailable")
        if node.target is not operator.getitem:
            unknown(missing, "call.writes", "schema_unavailable")
    else:
        if op not in schemas:
            schemas[op] = declaration(op, schema)
        missing.extend(schemas[op]["missing"])

    writes = []
    edges = iter(enumerate(row["inputs"]))

    def argument(v, key, path):
        writable = False
        if schema:
            for i, arg in enumerate(schema.arguments):
                if key in (i, arg.name):
                    writable = arg.alias_info and arg.alias_info.is_write
                    break

        def edge(source, location):
            i, item = next(edges)
            assert item["id"] == source.name
            if isinstance(item["tensor"], dict) and "shape" in item["tensor"]:
                for field in ("stride", "storage_offset", "storage_id"):
                    if item["tensor"].get(field) is None:
                        unknown(missing, f"inputs[{i}].tensor.{field}", "unsupported_layout"
                                if item["tensor"]["layout"] != "strided" else "not_captured")
            if item["tensor"] is None:
                unknown(missing, f"inputs[{i}].tensor")
            ref = dict(edge=i)
            if writable:
                writes.append(ref)
            return ref

        return encode(v, path, missing, edge)

    args = [argument(v, i, f"call.args[{i}]") for i, v in enumerate(node.args)]
    kwargs = {k: argument(v, k, "call.kwargs."+k) for k, v in node.kwargs.items()}
    if schema and not schema.returns:
        returns = None
    elif value is None and ("val" not in node.meta or not schema or
                            not isinstance(schema.returns[0].type, torch.OptionalType)):
        returns = unknown(missing, "call.returns")
    else:
        returns = return_tree(value, missing)

    # make_fx snapshots tensor metadata independently on each node.
    if node.target is operator.getitem and isinstance(row["inputs"][0]["tensor"], (list, dict)):
        index = node.args[1]
        tree = row["inputs"][0]["tensor"]
        if isinstance(tree, dict) and str(index) in tree:
            row["output"] = tree[str(index)]
        elif isinstance(tree, list) and isinstance(index, int) and -len(tree) <= index < len(tree):
            row["output"] = tree[index]
    if schema and len(schema.returns) == 1 and writes and isinstance(value, torch.Tensor):
        alias = schema.returns[0].alias_info
        if alias and alias.is_write and len(writes) == 1:
            target = row["inputs"][writes[0]["edge"]]["tensor"]
            if (isinstance(target, dict) and target.get("storage_id") is not None
                    and target["storage_id"] == row["output"]["storage_id"]):
                row["output"]["tensor_id"] = target["tensor_id"]

    row["call"] = dict(schema_ref=op if schema else None, args=args, kwargs=kwargs,
                       writes=writes, returns=returns)
    module = node.meta.get("custom", {}).get("model_trace_path")
    if module:
        row["module"] = module
        layer = re.search(r"(?:^|\.)layers\.(\d+)(?:\.|$)", module)
        if layer:
            row["layer"] = int(layer[1])


def execution_graph(schemas, *, runs, config=None, phase="decode", capture_method="make_fx.fake", **info):
    summary = {k: getattr(config, k) for k in (
        "hidden_size", "num_attention_heads", "num_key_value_heads", "head_dim",
        "num_hidden_layers", "num_experts", "n_routed_experts", "num_experts_per_tok")
        if getattr(config, k, None) is not None}
    for run in runs:
        route = run.get("route", {})
        for node in run["nodes"]:
            op = node["op"]
            if op == "model_trace.grouped_mm.default":
                if route.get("expert_tokens") is None:
                    unknown(node["missing"], "op_context.group_rows")
                node["op_context"] = dict(group_rows=route.get("expert_tokens"),
                                          weight_axes="GNK", source="simulated",
                                          grouping="rows_per_local_expert")
            elif op in ("model_trace.dispatch.default", "model_trace.combine.default"):
                ctx = dict(source="simulated", rank=run["rank"], ep=run["ep"],
                           unit="token_copies_including_local", padding=0)
                if "send" in route and "receive" in route:
                    send, receive = route["send"], route["receive"]
                    if op == "model_trace.combine.default":
                        send, receive = receive, send
                    ctx.update(send=send, receive=receive)
                else:
                    for key in ("send", "receive"):
                        unknown(node["missing"], "op_context."+key)
                if "num_experts_per_tok" in summary:
                    ctx["top_k"] = summary["num_experts_per_tok"]
                node["op_context"] = ctx
            elif op == "aten.embedding.default" and node["inputs"]:
                weight = node["inputs"][0]["tensor"]
                if weight and weight.get("shape"):
                    node["op_context"] = dict(index_range=[0, weight["shape"][0]],
                                              upper_exclusive=True, source="weight_shape")
            elif "attention" in op and node["kind"] == "call_function" and "op_context" not in node:
                node["op_context"] = dict(phase=phase, source="configuration")
                for key in ("q_lens", "kv_lens", "q_layout", "kv_layout", "block_size", "block_table"):
                    unknown(node["missing"], "op_context."+key)
    return dict(graph_version=1, schema_table=schemas, capture_method=capture_method,
                phase=phase, model_config=summary, runs=runs, **info)
