"""Generate the execution graph v1 interoperability fixture without vLLM."""
import json
from pathlib import Path

import torch
from torch.fx.experimental.proxy_tensor import make_fx

from model_trace.cpu.capture import _serialize, capture_forward
from model_trace.graph.execution import execution_graph
import model_trace.cpu.experts  # noqa: F401 - registers grouped_mm for FakeTensor.


class Views(torch.nn.Module):
    def forward(self, x, y):
        z = torch.empty_like(x)
        view = z.t()
        torch.add(x, y, out=z)
        read = view.sin()
        pair = x.split(2)
        a = x.clone()
        b = y.clone()
        torch._foreach_add_([a, b], 1)
        return (x @ y, x @ y.T, torch.add(x, y, alpha=2), torch.add(x, y, alpha=3),
                torch.cat([x, x], dim=0), x[1:, ::2], read, pair[1].cos(), a, b,
                torch.ops.aten.slice.Tensor(x, 0, None, 3), torch.max(x, dim=1))


def build():
    schemas = {}
    x, y = torch.empty(4, 4), torch.empty(4, 4)
    runs = []

    def add(nodes, n, route=None):
        runs.append(dict(tokens=n, context=0, rank=0, ep=1, dp=1, global_batch=n,
                         route=route or {}, nodes=nodes))

    add(capture_forward(Views(), x, y, schema_table=schemas), 4)
    for counts in ([8, 8, 8, 8], [32, 0, 0, 0]):
        nodes = capture_forward(lambda a, w: torch.ops.model_trace.grouped_mm(a, w),
                                torch.empty(32, 4), torch.empty(4, 8, 4), schema_table=schemas)
        for node in nodes:
            if node["kind"] == "call_function":
                node["origin"] = "synthetic_ep"
        add(nodes, 32, dict(expert_tokens=counts))

    # Deliberately remove metadata to exercise partial export separately.
    graph = make_fx(lambda a, b: a + b, tracing_mode="fake")(x, y)
    next(n for n in graph.graph.nodes if n.op == "call_function").meta.pop("val")
    add(_serialize(graph, None, schemas), 4)
    return execution_graph(schemas, runs=runs, phase="example", model="OperatorExamples",
                           torch=torch.__version__, vllm="N/A", scope="FX contract regression")


if __name__ == "__main__":
    target = Path("outputs/op-model/execution_graph.json")
    target.parent.mkdir(exist_ok=True, parents=True)
    target.write_text(json.dumps(build(), ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    print(target)
