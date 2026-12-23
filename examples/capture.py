"""Run with python -m examples.capture from the repository root."""
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from model_trace.execution import execution_graph
from torch._subclasses.fake_tensor import FakeTensorMode

from model_trace.capture import capture_forward
from model_trace.report import analyze, render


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


def main():
    schemas = {}
    output = Path("outputs/tiny")
    output.mkdir(parents=True, exist_ok=True)
    with FakeTensorMode(allow_fallback_kernels=False):
        model = TinyBlock().eval()
        ids = torch.empty(4, dtype=torch.long)
        nodes = capture_forward(model, ids, torch.full_like(ids, 128), schema_table=schemas)
    for node in nodes:
        node["origin"] = "cpu_fx"
    run = dict(tokens=4, context=128, rank=0, ep=1, dp=1, global_batch=4,
               nodes=nodes, route={},
               parameter_bytes=sum(p.numel() * p.element_size() for p in model.parameters()))
    # No attention or KV cache in this minimal block.
    analyze(run, SimpleNamespace(hidden_size=32, num_attention_heads=1,
                                 num_key_value_heads=0, num_hidden_layers=1), 4)
    data = execution_graph(schemas, phase="example", model="TinyBlock", torch=torch.__version__, vllm="N/A", runs=[run])
    (output / "execution_graph.json").write_text(json.dumps(data, indent=2), encoding="utf8")
    (output / "graph.html").write_text(render(data), encoding="utf8")
    print(f"{len(nodes)} FX nodes written to {output}")


if __name__ == "__main__":
    main()
