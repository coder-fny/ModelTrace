"""Exercise CPU export in a temporary directory without saved user traces."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json
import unittest
from unittest.mock import patch

from model_trace.auto_trace import export
from model_trace.demo import synthetic_case


class AutoTests(unittest.TestCase):
    def test_coverage(self):
        for origin, status in (("cpu_fx", "captured"), ("shape_rule", "partial"), (None, "blocked")):
            with self.subTest(status=status), TemporaryDirectory() as tmp:
                folder = Path(tmp)
                args = SimpleNamespace(output=folder, model=Path("example"))
                nodes = [dict(n, kind="call_function", origin=origin) for n in synthetic_case()["flow_calls"]]
                graph = dict(scope="test", adaptation="test", runs=[dict(tokens=4, ep=1, nodes=nodes)])
                with patch("model_trace.auto_trace.meta_status", return_value=True):
                    export(args, graph if origin else None, [])
                read = lambda name: json.loads((folder / (name+".json")).read_text())
                self.assertEqual(read("coverage")["status"], status)
                self.assertEqual((folder/"trace_view.json").exists(), bool(origin))
                self.assertEqual(sum(r["calls"] for r in read("operator_list")), 6 if origin else 0)
                for row in read("tensor_lifecycle"):
                    self.assertLessEqual(row["created"], row["last_direct_use"])
