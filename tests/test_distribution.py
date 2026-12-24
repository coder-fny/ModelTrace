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
            self.assertEqual(trace["views"][0]["actual_lanes"], 3)
            kernels = [e for e in events if e["ph"] == "X" and e["pid"] == 1 and "device_node" in e.get("args", {})]
            self.assertEqual(len(kernels), 1205)
            actual = [e for e in events if e["pid"] == 1 and e["ph"] == "X"]
            self.assertEqual([e["name"] for e in actual if e["cat"] == "Layer"],
                             ["Input", *[f"Layer {i}" for i in range(40)], "Output"])
            for i in range(3):
                self.assertEqual({e["cat"] for e in actual if 3+i*3 <= e["tid"] <= 5+i*3},
                                 {"Module", "Operator", "NPU"})
            self.assertFalse(any(" ∥ " in e["name"] for e in actual))
            engram = [e for e in actual if e["cat"] == "Module" and e["args"].get("physical_stream") == 53]
            self.assertEqual([e["name"] for e in engram], ["Engram"])
            start = next(e["ts"] for e in actual if e["name"] == "Layer 0")
            self.assertTrue(engram[0]["ts"] < start < engram[0]["ts"] + engram[0]["dur"])
            self.assertTrue(any(e["args"].get("python_stack") and e["args"].get("inputs") for e in kernels))
            for pid in (1, 2):
                starts, ends = [[e["id"] for e in events if e["pid"] == pid and e["ph"] == ph]
                                for ph in ("s", "f")]
                self.assertTrue(starts)
                self.assertCountEqual(starts, ends)
        for opt in ([], ["run"], ["demo"]):
            result = subprocess.run([sys.executable, "-m", "model_trace", *opt, "--help"],
                                    check=True, capture_output=True, text=True)
            self.assertIn("model-trace", result.stdout)
