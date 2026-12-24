import unittest

from model_trace.operators import compare, cpu_trace, signatures


class OperatorTests(unittest.TestCase):
    def test_synthetic_graph(self):
        from model_trace.demo import synthetic_case
        nodes = [dict(n, kind="call_function", origin="synthetic") for n in synthetic_case()["flow_calls"]]
        trace = cpu_trace(dict(runs=[dict(tokens=4, ep=1, nodes=nodes)]))
        self.assertEqual(len(signatures(trace)), 6)
        self.assertFalse(any(e.get("cat") == "Kernel" for e in trace["traceEvents"]))
        self.assertCountEqual(*[[e["id"] for e in trace["traceEvents"] if e["ph"] == ph]
                                for ph in ("s", "f")])

    def test_actual_only(self):
        from model_trace.demo import demo_trace
        trace = demo_trace()
        self.assertEqual(len(signatures(trace)), 6)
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
