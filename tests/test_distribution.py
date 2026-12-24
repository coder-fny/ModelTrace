"""Smoke tests shared by source and installed distributions."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from model_trace.bundled import DSV41_SHAPE, QWEN_DEMO


class DistributionTests(unittest.TestCase):
    def test_bundled_examples(self):
        self.assertEqual(json.loads(DSV41_SHAPE.read_text())["text_config"]["n_routed_experts"], 384)
        self.assertEqual(json.loads((QWEN_DEMO / "config.json").read_text())["model_type"], "qwen3_moe")

    def test_demo_and_help(self):
        with TemporaryDirectory() as tmp:
            subprocess.run([sys.executable, "-m", "model_trace", "demo", "--output", tmp], check=True)
            output = Path(tmp) / "trace_view.json"
            self.assertEqual(list(Path(tmp).iterdir()), [output])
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
