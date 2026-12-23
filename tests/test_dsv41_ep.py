import json
from pathlib import Path
import unittest

from model_trace.dsv41_ep import EPS, simulate, validate_graph


class EPTests(unittest.TestCase):
    def test_graph(self):
        path = Path(__file__).parent / "fixtures/runs/dsv41/execution_graph.json"
        for run in json.loads(path.read_text())["runs"]:
            self.assertEqual(validate_graph(run), 520)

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
