"""Optional logical EP for models exposing the vLLM expert factory."""
from inspect import getmodule
from types import SimpleNamespace
from unittest.mock import patch

import torch

# Meta-only operators have no numerical fallback.
lib = torch.library.Library("model_trace", "DEF")
lib.define("dispatch(Tensor x, Tensor gate, int rows) -> Tensor")
lib.define("grouped_mm(Tensor x, Tensor w) -> Tensor")
lib.define("swiglu(Tensor x) -> Tensor")
lib.define("combine(Tensor x, Tensor gate) -> Tensor")
lib.impl("dispatch", lambda x, gate, rows: x.new_empty((rows, x.size(1))), "Meta")
lib.impl("grouped_mm", lambda x, w: x.new_empty((x.size(0), w.size(1))), "Meta")
lib.impl("swiglu", lambda x: x.new_empty((x.size(0), x.size(1)//2)), "Meta")
lib.impl("combine", lambda x, gate: x.new_empty((gate.size(0), x.size(1))), "Meta")


class Experts(torch.nn.Module):
    def __init__(self, route, *, hidden_size, intermediate_size, gate, **kw):
        super().__init__()
        if kw["shared_experts"] is not None or kw["quant_config"] is not None:
            raise ValueError("Shared experts and quantization are unsupported")
        self.gate = gate
        e, h, m = len(route["expert_tokens"]), hidden_size, intermediate_size
        self.rows = sum(route["expert_tokens"])
        self.up = torch.nn.Parameter(torch.empty(e, 2*m, h))
        self.down = torch.nn.Parameter(torch.empty(e, h, m))

    def forward(self, hidden_states, router_logits):
        op = torch.ops.model_trace
        gate = self.gate(router_logits)[0]
        x = op.dispatch(hidden_states, gate, self.rows)
        x = op.swiglu(op.grouped_mm(x, self.up))
        return op.combine(op.grouped_mm(x, self.down), gate)


def virtual_experts(stack, model_cls, route, ep):
    """Only override an explicitly requested, compatible logical EP factory."""
    module = getmodule(model_cls)
    if not all(callable(getattr(module, name, None)) for name in ("FusedMoEFactory", "get_ep_group")):
        raise ValueError("Logical EP requires a compatible FusedMoEFactory and get_ep_group. Try --ep 1")
    group = SimpleNamespace(device_group=SimpleNamespace(size=lambda: ep))
    stack.enter_context(patch.object(module, "get_ep_group", return_value=group))
    stack.enter_context(patch.object(module, "FusedMoEFactory", lambda **kw: Experts(route, **kw)))
