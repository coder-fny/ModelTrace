"""Run with python -m examples.capture from the repository root."""
from pathlib import Path

import torch
from model_trace.graph.execution import execution_graph
from torch._subclasses.fake_tensor import FakeTensorMode

from model_trace.recording.dispatch import DispatchRecorder
from model_trace.operators import cpu_trace
from model_trace.artifacts import publish


class TinyBlock(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.tokens = torch.nn.Embedding(128, 32)
        self.positions = torch.nn.Embedding(256, 32)
        self.up = torch.nn.Linear(32, 64, bias=False)
        self.down = torch.nn.Linear(64, 32, bias=False)

    def forward(self, ids, pos):
        x = self.tokens(ids) + self.positions(pos)
        return self.down(torch.relu(self.up(x))) + x


def capture(model, ids, pos, origin):
    recorder = DispatchRecorder(model)
    with recorder.layers([model]), recorder, torch.no_grad():
        model(ids, pos)
    nodes = recorder.graph_nodes
    for node in nodes:
        node["origin"] = origin
    run = dict(tokens=4, context=128, rank=0, ep=1, dp=1, global_batch=4,
               nodes=nodes, route={},
               parameter_bytes=sum(p.numel() * p.element_size() for p in model.parameters()))
    return execution_graph(recorder.schemas, phase="example", model="TinyBlock",
                           capture_method=origin, torch=torch.__version__, vllm="N/A", runs=[run])


def main():
    output = Path("outputs/tiny")
    with FakeTensorMode(allow_fallback_kernels=False):
        model = TinyBlock().eval()
        ids = torch.empty(4, dtype=torch.long)
        data = capture(model, ids, torch.full_like(ids, 128), "cpu_fake_dispatch")
    publish(output, cpu_trace(data), data)


if __name__ == "__main__":
    main()
