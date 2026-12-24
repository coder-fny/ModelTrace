"""Trace live PyTorch modules without installing vLLM."""
import json
import unittest
from types import SimpleNamespace

import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from model_trace.cpu.capture import capture_forward
from model_trace.cpu.report import analyze, render
from model_trace.cpu.experts import Experts
from model_trace.parallel.routing import routing


class Decoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Embedding(32, 8)
        self.proj = torch.nn.Linear(8, 12, bias=False)

    def forward(self, ids, pos, optional=None):
        x = self.embed(ids) + self.embed(pos)
        a, b = self.proj(x).split([8, 4], dim=-1)
        return a + x, b


class CaptureTests(unittest.TestCase):
    def check_graph(self, nodes):
        self.assertEqual(json.loads(json.dumps(nodes)), nodes)
        known = set()
        for node in nodes:
            self.assertNotIn(node["id"], known)
            self.assertTrue(set(node["deps"]) <= known)
            known.add(node["id"])
        self.assertEqual(nodes[-1]["kind"], "output")

    def test_decoder(self):
        with FakeTensorMode(allow_fallback_kernels=False):
            ids = torch.empty(4, dtype=torch.long)
            nodes = capture_forward(Decoder(), ids, torch.zeros_like(ids))
        self.check_graph(nodes)
        mm, = [n for n in nodes if n["op"] == "aten.mm.default"]
        self.assertEqual(mm["weights"][0]["name"], "proj.weight")
        self.assertEqual(mm["weights"][0]["storage"]["shape"], [12, 8])
        self.assertEqual(mm["inputs"][1]["tensor"]["shape"], [8, 12])
        self.assertEqual([i["tensor"]["shape"] for i in nodes[-1]["inputs"]],
                         [[4, 8], [4, 4]])
        self.assertTrue(any(isinstance(n["output"], list) for n in nodes))
        for n in nodes:
            n["origin"] = "cpu_fx"
        case = dict(nodes=nodes, route={}, tokens=4, context=8, ep=1, dp=1,
                    global_batch=4, rank=0, parameter_bytes=1408)
        hf = SimpleNamespace(hidden_size=8, num_attention_heads=2,
                             num_hidden_layers=1, num_key_value_heads=1)
        analyze(case, hf, 4)
        self.assertEqual(case["estimates"]["matmul_flops"], 768)
        self.assertIn("aten.mm.default", render(dict(model="Tiny", vllm="N/A", runs=[case])))

    def test_real_parameters(self):
        ids = torch.arange(4)
        nodes = capture_forward(Decoder(), ids, ids.clone())
        self.check_graph(nodes)
        mm = next(n for n in nodes if n["op"] == "aten.mm.default")
        self.assertEqual(mm["weights"][0]["name"], "proj.weight")

    def test_write_through_alias(self):
        class Write(torch.nn.Module):
            def forward(self, x, y):
                z = x.view(-1)
                torch.add(x, y, out=x)
                return z.sin(), y.cos()

        with FakeTensorMode(allow_fallback_kernels=False):
            nodes = capture_forward(Write(), torch.empty(2, 3), torch.empty(2, 3))
        self.check_graph(nodes)
        ops = {n["op"]: n for n in nodes}
        writer = ops["aten.add.out"]["id"]
        self.assertIn(writer, ops["aten.sin.default"]["deps"])
        self.assertNotIn(writer, ops["aten.cos.default"]["deps"])

    def test_experts(self):
        class Gate(torch.nn.Module):
            def forward(self, x):
                return (x,)

        with FakeTensorMode(allow_fallback_kernels=False):
            model = Experts(routing(8, 2, 2, 4, 0), hidden_size=8,
                            intermediate_size=12, gate=Gate(),
                            shared_experts=None, quant_config=None)
            nodes = capture_forward(model, torch.empty(4, 8), torch.empty(4, 8))
        self.check_graph(nodes)
        ops = [n for n in nodes if n["op"].startswith("model_trace.")]
        self.assertEqual([n["output"]["shape"] for n in ops],
                         [[8, 8], [8, 24], [8, 12], [8, 8], [4, 8]])
        self.assertEqual(ops[1]["weights"][0]["name"], "up")
