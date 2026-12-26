"""Exercise the analysis code directly without the tracing runtime."""
import unittest

from model_trace.parallel.routing import routing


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
