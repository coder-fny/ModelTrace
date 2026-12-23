"""Record the outer dispatcher calls of an eager forward without replacing kernels."""
from contextlib import ExitStack, contextmanager
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

from model_trace.capture import _metadata


def tensors(value):
    return [t for t in tree_leaves(value) if isinstance(t, torch.Tensor)]


class DispatchRecorder(TorchDispatchMode):
    """A single forward. Keep tensors alive so object and storage IDs stay unique."""

    def __init__(self, model):
        super().__init__()
        self.names = {id(p): name for name, p in model.named_parameters()}
        self.weights = {p.untyped_storage(): name for name, p in model.named_parameters()}
        self.producer = {}
        self.storage_source = {}
        self.last_write = {}
        self.records = []
        self.layer = "Input"

    @contextmanager
    def layers(self, layers):
        def enter(index):
            def hook(module, inputs):
                self.layer = f"Layer {index}"
            return hook

        def leave(module, inputs, output):
            self.layer = "Output"

        with ExitStack() as stack:
            for index, layer in enumerate(layers):
                stack.enter_context(layer.register_forward_pre_hook(enter(index)))
                stack.enter_context(layer.register_forward_hook(leave))
            yield

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        index = len(self.records)
        name = f"MT/{index}/{func}"
        with torch.profiler.record_function(name):
            out = func(*args, **kwargs)
        self.records.append((self.layer, func, args, kwargs, out))
        return out

    def nodes(self):
        rows = []
        self.producer.clear()
        self.storage_source.clear()
        self.last_write.clear()
        for index, (layer, func, args, kwargs, out) in enumerate(self.records):
            inputs, deps, weights = [], [], []
            for t in tensors((args, kwargs)):
                key = t.untyped_storage()
                source = self.producer.get(id(t), self.storage_source.get(key))
                writer = self.last_write.get(key)
                param = self.names.get(id(t), self.weights.get(key))
                inputs.append(dict(tensor=_metadata(t), source=source, weight=param))
                deps.extend(i for i in (source, writer) if i is not None)
                if param:
                    weights.append(param)
            writes = []
            for i, arg in enumerate(func._schema.arguments):
                if arg.alias_info and arg.alias_info.is_write:
                    actual = args[i] if i < len(args) else kwargs.get(arg.name)
                    for t in tensors(actual):
                        writes.append(dict(argument=arg.name, tensor=_metadata(t)))
                        self.last_write[t.untyped_storage()] = index
            for t in tensors(out):
                self.producer[id(t)] = index
                self.storage_source.setdefault(t.untyped_storage(), index)
            rows.append(dict(id=index, op=str(func), layer=layer, inputs=inputs,
                             writes=writes, weights=weights, deps=list(dict.fromkeys(deps)), output=_metadata(out)))
        return rows
