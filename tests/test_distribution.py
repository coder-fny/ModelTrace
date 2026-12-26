"""Smoke tests shared by source and installed distributions."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


class DistributionTests(unittest.TestCase):
    def test_demo_and_help(self):
        with TemporaryDirectory() as tmp:
            subprocess.run([sys.executable, "-m", "model_trace", "demo", "--output", tmp], check=True)
            output = Path(tmp) / "trace_view.json"
            graph_file = output.with_name("execution_graph.json")
            self.assertEqual(set(Path(tmp).iterdir()), {output, graph_file})
            graph = json.loads(graph_file.read_bytes())
            self.assertTrue(graph["synthetic"])
            self.assertEqual(len(graph["runs"][0]["nodes"]), 6)
            self.assertEqual(graph["device_graph"]["peak_concurrency"], 3)
            trace = json.loads(output.read_bytes())
            events = trace["traceEvents"]
            self.assertEqual({e["pid"] for e in events}, {1, 2})
            self.assertTrue(trace["synthetic"])
            self.assertEqual(trace["views"][0]["actual_lanes"], 3)
            actual = [e for e in events if e["pid"] == 1 and e["ph"] == "X"]
            self.assertEqual(sum(e["cat"] == "Synthetic Kernel" for e in actual), 6)
            for i in range(3):
                self.assertEqual({e["cat"] for e in actual if 3+i*3 <= e["tid"] <= 5+i*3},
                                 {"Module", "Operator", "Synthetic Kernel"})
            self.assertFalse(any(" ∥ " in e["name"] for e in actual))
            for pid in (1, 2):
                starts, ends = [[e["id"] for e in events if e["pid"] == pid and e["ph"] == ph]
                                for ph in ("s", "f")]
                self.assertTrue(starts)
                self.assertCountEqual(starts, ends)
        for opt in ([], ["run"], ["demo"]):
            result = subprocess.run([sys.executable, "-m", "model_trace", *opt, "--help"],
                                    check=True, capture_output=True, text=True)
            self.assertIn("model-trace", result.stdout)
            self.assertNotIn("opportunities", result.stdout)
            self.assertNotIn("--replay", result.stdout)
