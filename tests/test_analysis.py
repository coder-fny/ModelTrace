"""Exercise the analysis code directly without the tracing runtime."""
import unittest
from types import SimpleNamespace

from model_trace.cpu.report import analyze
from model_trace.parallel.routing import routing
from model_trace.cpu.timeline import static_trace


class AnalysisTests(unittest.TestCase):
    def test_route_conservation(self):
        ranks = [routing(12, 3, 4, 5, rank) for rank in range(4)]
        for src, route in enumerate(ranks):
            self.assertEqual(sum(route["send"]), 15)
            self.assertEqual(sum(route["expert_tokens"]), sum(route["receive"]))
            for dst, count in enumerate(route["send"]):
                self.assertEqual(count, ranks[dst]["receive"][src])

    def test_invalid_ep(self):
        with self.assertRaises(ValueError):
            routing(10, 2, 4, 3, 0)

    def test_estimates(self):
        hf = SimpleNamespace(hidden_size=8, num_attention_heads=2,
                             num_hidden_layers=1, num_key_value_heads=1)
        nodes = [
            dict(id="x", op="model_trace.dispatch.default", inputs=[]),
            dict(id="y", op="aten.mm.default", output={"shape": [4, 6]},
                 inputs=[{"id": "x", "tensor": {"shape": [4, 8]}}]),
        ]
        run = dict(tokens=2, context=3, nodes=nodes, rank=0,
                   route=routing(4, 2, 2, 2, 0))
        analyze(run, hf, 2)
        self.assertEqual(nodes[0]["last_direct_use"], 1)
        self.assertEqual(run["estimates"], dict(
            matmul_flops=384, logical_kv_bytes=128, remote_activation_send_bytes=64))

    def test_static_clock(self):
        def event(name, start, duration, category="cpu_op"):
            return dict(pid=1, tid=1, name=name, ts=start, dur=duration,
                        ph="X", cat=category)

        profile = dict(traceEvents=[
            event("layer", 0, 100, "user_annotation"),
            event("aten::linear", 2, 20), event("aten::mm", 3, 10),
            event("aten::view", 30, 4), event("aten::relu", 60, 5)])
        events = static_trace(profile)["traceEvents"]
        self.assertEqual([(x["name"], x["ts"], x["dur"]) for x in events],
                         [("layer", 0, 2), ("aten::linear", 0, 1), ("aten::relu", 1, 1)])
