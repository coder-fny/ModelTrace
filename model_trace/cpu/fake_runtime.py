"""Scoped dtype-only conversion for fake inference modules with weak references."""
from unittest.mock import patch

import torch
from torch._subclasses.fake_tensor import FakeTensor


def fake_conversion_guard():
    original = torch.nn.Module.to

    def to(module, *args, **kwargs):
        dtype = kwargs.get("dtype")
        if args or set(kwargs) != {"dtype"} or not isinstance(dtype, torch.dtype) or not dtype.is_floating_point:
            return original(module, *args, **kwargs)
        tensors = [*module.parameters(), *module.buffers()]
        if not tensors or not all(isinstance(t, FakeTensor) and t.grad is None for t in tensors):
            return original(module, **kwargs)
        # Rebind only changed tensors, preserving ties within this subtree.
        converted = {}
        for submodule in module.modules():
            for group in (submodule._parameters, submodule._buffers):
                for name, t in group.items():
                    if t is None or not t.is_floating_point() or t.dtype == dtype:
                        continue
                    if t not in converted:
                        value = t.to(dtype=dtype)
                        if group is submodule._parameters:
                            value = torch.nn.Parameter(value, requires_grad=t.requires_grad)
                            for k, v in vars(t).items():
                                if not k.startswith("_") and k not in vars(value):
                                    setattr(value, k, v)
                        converted[t] = value
                    group[name] = converted[t]
        return module

    return patch.object(torch.nn.Module, "to", to)


def dsv41_initialization(stack):
    """Only stand in for GPU object construction, never simulate stream timing."""
    from vllm_trace.fp8 import ShapeKernel
    from vllm.model_executor.layers.quantization import fp8
    stack.enter_context(fake_conversion_guard())
    stack.enter_context(patch.object(torch.cuda, "Stream", torch.cpu.Stream))
    stack.enter_context(patch.object(torch.cuda, "Event", torch.cpu.Event))
    stack.enter_context(patch.object(fp8, "init_fp8_linear_kernel", lambda **kw: ShapeKernel()))
