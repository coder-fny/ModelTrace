"""Single-rank, balanced traffic simulation with real local NPU operations."""
import torch
from torch import nn


class ExpertReplay(nn.Module):
    def __init__(self, gate, shared, hidden, intermediate, topk, counts, dtype):
        super().__init__()
        self.gate, self.shared, self.topk = gate, shared, topk
        self.register_buffer("counts", torch.tensor(counts, dtype=torch.int64, device="npu"))
        def weight(o, i):
            return nn.Parameter(torch.empty(len(counts), o, i, dtype=dtype, device="npu").uniform_(-.01,.01))
        self.up = weight(2*intermediate, hidden)
        self.down = weight(hidden, intermediate)

    def forward(self, hidden_states, router_logits=None, **kwargs):
        import torch_npu
        x = hidden_states
        scores = self.gate(x if router_logits is None else router_logits)
        (scores[0] if isinstance(scores, tuple) else scores).topk(self.topk)
        def gmm(a, w):
            return torch_npu.npu_grouped_matmul(
                [a], [w.transpose(1, 2)], group_list=self.counts, split_item=3,
                group_type=0, group_list_type=1)[0]
        up = gmm(x.repeat(self.topk, 1), self.up)
        down = gmm(torch_npu.npu_swiglu(up, dim=-1), self.down)
        y = down.view(self.topk, len(x), -1).mean(0)
        return y if self.shared is None else y + self.shared(x)


def qwen_factory(scenario):
    def create(*, gate, shared_experts, hidden_size, intermediate_size, top_k, **kwargs):
        return ExpertReplay(gate, shared_experts, hidden_size, intermediate_size, top_k,
                            scenario["route"]["expert_tokens"], torch.get_default_dtype())
    return create
