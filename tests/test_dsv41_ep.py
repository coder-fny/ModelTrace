import unittest

from model_trace.dsv41_ep import EPS, simulate, validate_graph


class EPTests(unittest.TestCase):
    def test_graph(self):
        case = simulate(4, 64)
        def call(op, shape, weight=None):
            return dict(op=op, output=dict(shape=shape), inputs=[{}, dict(tensor=dict(shape=weight))])
        mm = lambda width: call("aten.mm.default", [4, width])
        layer = [mm(1280), mm(32768), call("aten.mm.default", [32, 1024]), mm(5120), mm(384),
                 call("model_trace.dispatch.default", [24, 5120]),
                 call("model_trace.grouped_mm.default", [24, 4608], [6, 4608, 5120]),
                 call("model_trace.swiglu.default", [24, 2304]),
                 call("model_trace.grouped_mm.default", [24, 5120], [6, 5120, 2304]),
                 call("model_trace.combine.default", [4, 5120]), mm(4608),
                 call("model_trace.swiglu.default", [4, 2304]), mm(5120)]
        run = dict(tokens=4, ep=64, rank=0, route=case["route"], nodes=layer*40)
        self.assertEqual(validate_graph(run), 520)
        with self.assertRaises(ValueError):
            validate_graph(dict(run, nodes=run["nodes"][:-1]))

    def test_routes(self):
        for ep in EPS:
            for b in [1, 4, 17, 64, 256]:
                for rank in [0, ep - 1]:
                    case = simulate(b, ep, rank)
                    route = case["route"]
                    r, e = b * 6, 384 // ep
                    self.assertEqual(route["expert_tokens"], [r//e + (i < r%e) for i in range(e)])
                    self.assertEqual(route["receive"], [r//ep + ((rank-i*r)%ep < r%ep) for i in range(ep)])
                    self.assertEqual(route["send"], [r//ep + ((i-rank*r)%ep < r%ep) for i in range(ep)])
                    up = next(o for o in case["ops"] if o["name"] == "GMM Up")
                    self.assertEqual(up["inputs"], [[r, 5120], [e, 4608, 5120], [e]])
                    self.assertEqual(up["outputs"], [[r, 4608]])

    def test_bounds(self):
        for args in [(0,64), (257,8), (4,7), (1,64,64)]:
            with self.assertRaises(ValueError):
                simulate(*args)
