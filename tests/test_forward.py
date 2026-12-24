"""Validate demo dependencies and track layout using synthetic events."""
import unittest

from model_trace.demo import synthetic_case, demo_trace


class ExampleTests(unittest.TestCase):
    def test_dag(self):
        seen = set()
        for node in synthetic_case()["flow_calls"]:
            self.assertNotIn(node["id"], seen)
            self.assertTrue(set(node["deps"]) <= seen)
            seen.add(node["id"])

    def test_profile(self):
        events = demo_trace()["traceEvents"]
        endpoints = {(e["pid"], e["tid"], e["ts"]) for e in events if e["ph"] == "X"}
        for e in events:
            if e["ph"] in ("s", "f"):
                self.assertIn((e["pid"], e["tid"], e["ts"]), endpoints)

    def test_dependency_order(self):
        events = demo_trace()["traceEvents"]
        for pid in (1, 2):
            ops = {e["args"]["graph_node"]: e for e in events
                   if e["pid"] == pid and e.get("cat") == "Operator"}
            self.assertEqual(len(ops), 6)
            for node in synthetic_case()["flow_calls"]:
                for parent in node["deps"]:
                    self.assertLessEqual(ops[parent]["ts"]+ops[parent]["dur"], ops[node["id"]]["ts"])
