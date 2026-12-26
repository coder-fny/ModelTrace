"""Public CPU and demo exports share the two-file contract."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from model_trace.artifacts import publish
from model_trace.auto_trace import export
from model_trace.demo import synthetic_case


class AutoTests(unittest.TestCase):
    def test_coverage(self):
        for origin, status in (("cpu_fx", "captured"), ("shape_rule", "partial")):
            with self.subTest(status=status), TemporaryDirectory() as tmp:
                folder = Path(tmp)
                nodes = [dict(n, origin=origin) for n in synthetic_case()["flow_calls"]]
                graph = dict(scope="test", adaptation="test", runs=[dict(tokens=4, ep=1, nodes=nodes)])
                export(SimpleNamespace(output=folder), graph)
                self.assertEqual(sorted(p.name for p in folder.iterdir()), ["execution_graph.json", "trace_view.json"])
                result = json.loads((folder / "execution_graph.json").read_text())
                self.assertEqual(result["coverage"]["status"], status)
                self.assertEqual(result["coverage"]["origins"], {origin: 6})
                self.assertEqual(len(result["runs"][0]["nodes"]), 6)

    def test_failed_publication_and_existing_results(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "new"
            with self.assertRaises(ValueError):
                publish(root, {}, {"bad": float("nan")})
            self.assertEqual(list(Path(tmp).iterdir()), [])
            publish(root, {"original": True}, {})
            with self.assertRaises(ValueError):
                publish(root, {}, {})
            self.assertTrue(json.loads((root / "trace_view.json").read_bytes())["original"])
