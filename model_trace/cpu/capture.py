"""Capture a two-input forward as JSON-compatible FX nodes."""
import torch
from torch.fx.experimental.proxy_tensor import make_fx
from torch.utils._pytree import tree_leaves

from model_trace.graph.execution import Identities, module_paths, record_call, storage_of


def _metadata(value):
    if isinstance(value, torch.Tensor):
        return {"shape": list(value.shape), "dtype": str(value.dtype).removeprefix("torch.")}
    if isinstance(value, (tuple, list)):
        return [_metadata(item) for item in value]
    if isinstance(value, dict):
        return {str(k): _metadata(v) for k, v in value.items()}
    return None


def _storages(value):
    # Keep storage objects alive. Fake tensors may all have null data pointers.
    return tuple(dict.fromkeys(
        key for t in tree_leaves(value)
        if isinstance(t, torch.Tensor) and (key := storage_of(t)) is not None
    ))


def _arguments(node):
    schema = getattr(node.target, "_schema", None)
    if schema is not None:
        for i, arg in enumerate(schema.arguments):
            value = node.args[i] if i < len(node.args) else node.kwargs.get(arg.name)
            yield arg, value


def _serialize(graph, model, schemas):
    ids = Identities()
    params = model.named_parameters() if isinstance(model, torch.nn.Module) else ()
    names = {id(p): name for name, p in params}
    outputs, storage, owners, writers = {}, {}, {}, {}
    devices = {}
    rows = []
    for node in graph.graph.nodes:
        missing = []
        value = node.meta.get("val")
        if node.op == "get_attr":
            attr = getattr(graph, node.target)
            if value is None:
                value = attr
            if id(attr) in names:
                for key in _storages(value):
                    owners[key] = (names[id(attr)], _metadata(attr))

        inputs, weights, deps = [], [], []
        for operand in tree_leaves((node.args, node.kwargs)):
            if not isinstance(operand, torch.fx.Node):
                continue
            edge = dict(id=operand.name, tensor=outputs[operand])
            if operand in devices:
                edge["device_type"] = devices[operand]
            inputs.append(edge)
            deps.append(operand.name)
            for key in storage[operand]:
                if key in owners:
                    name, meta = owners[key]
                    weights.append(dict(name=name, operand=operand.name, storage=meta))
                if key in writers:
                    deps.append(writers[key])

        if isinstance(value, torch.Tensor):
            devices[node] = value.device.type
        outputs[node] = ids.metadata(value, missing)
        storage[node] = _storages(value)
        op = str(node.target)
        if node.op == "call_function" and " at 0x" in op:
            op = getattr(node.target, "__qualname__", type(node.target).__qualname__)
        rows.append(dict(id=node.name, kind=node.op, op=op,
                         inputs=inputs, weights=weights, deps=list(dict.fromkeys(deps)),
                         output=outputs[node], missing=missing, origin="cpu_fx"))
        if node.op == "call_function":
            record_call(node, rows[-1], schemas, value)
            outputs[node] = rows[-1]["output"]

        for arg, actual in _arguments(node):
            alias = arg.alias_info
            if alias is None:
                continue
            for source in tree_leaves(actual):
                if not isinstance(source, torch.fx.Node):
                    continue
                if alias.is_write:
                    for key in storage[source]:
                        writers[key] = node.name
                # Real parameters can be converted to fake tensors at the first
                # view, so get_attr and its transpose may have different storage.
                if source.op == "get_attr" and len(node.target._schema.returns) == 1:
                    result = node.target._schema.returns[0].alias_info
                    if result and alias.after_set & result.after_set:
                        for key in storage[source]:
                            if key in owners:
                                for dest in storage[node]:
                                    owners[dest] = owners[key]
    return rows


@torch.no_grad()
def capture_forward(model, ids, pos, *, schema_table=None):
    """Trace only the supplied path. Let missing fake kernels reach Adaptation."""
    def forward(arg0, arg1):
        return model(arg0, arg1)

    with module_paths(model):
        graph = make_fx(forward, tracing_mode="fake", _allow_non_fake_inputs=True)(ids, pos)
    return _serialize(graph, model, schema_table if schema_table is not None else {})
