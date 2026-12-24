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
            page = (Path(tmp) / "TraceView.html").read_text()
            self.assertIn("GMM Up", page)
            self.assertNotIn("__DATA__", page)
        for opt in ([], ["run"], ["demo"]):
            result = subprocess.run([sys.executable, "-m", "model_trace", *opt, "--help"],
                                    check=True, capture_output=True, text=True)
            self.assertIn("model-trace", result.stdout)
