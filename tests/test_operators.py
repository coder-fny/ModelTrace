import json
from pathlib import Path
import unittest

from model_trace.operators import compare, cpu_trace, signatures


class OperatorTests(unittest.TestCase):
    def test_saved_graphs(self):
        for path in (Path(__file__).parent / "fixtures/runs").glob("*/execution_graph.json"):
            with self.subTest(model=path.parent.name):
                trace = cpu_trace(json.loads(path.read_bytes()))
                self.assertTrue(signatures(trace))
                self.assertFalse(any(e.get("cat") == "Kernel" for e in trace["traceEvents"]))
                self.assertCountEqual(*[[e["id"] for e in trace["traceEvents"] if e["ph"] == ph]
                                        for ph in ("s", "f")])

    def test_actual_only(self):
        import gzip
        path = Path(__file__).parents[1] / "model_trace/samples/trace_view.json.gz"
        trace = json.loads(gzip.decompress(path.read_bytes()))
        self.assertEqual(len(signatures(trace)), 1037)
        trace["traceEvents"] = [e for e in trace["traceEvents"] if e["pid"] == 2]
        self.assertFalse(signatures(trace))

    def test_eager_against_fake(self):
        import torch
        from examples.capture import TinyBlock, capture
        from torch._subclasses.fake_tensor import FakeTensorMode

        def run(origin):
            ids = torch.arange(4)
            return cpu_trace(capture(TinyBlock().eval(), ids, ids+128, origin))

        eager = run("cpu_eager")
        with FakeTensorMode(allow_fallback_kernels=False):
            fake = run("cpu_fake_dispatch")
        self.assertEqual(len(signatures(fake)), 9)
        self.assertTrue(compare(eager, fake)["match"])
        last = fake["traceEvents"][-1]["args"]
        for key, change in (("operator", "different"), ("producers", []),
                            ("tensor_outputs", dict(shape=[5], dtype="float32"))):
            old = last[key]
            last[key] = change
            self.assertEqual(compare(eager, fake)["first_difference"]["index"], 8)
            last[key] = old
