"""Validate the six saved CPU discovery examples in runs/."""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).parent / "fixtures" / "runs"


def read(case, name):
    return json.loads((ROOT / case / (name + ".json")).read_text(encoding="utf8"))


class AutoTests(unittest.TestCase):
    def test_blocked(self):
        result = read("dsv41-strict", "coverage")
        self.assertEqual(result["status"], "blocked")
        self.assertEqual(result["blockers"][0]["stage"], "model_init")
        self.assertFalse((ROOT/"dsv41-strict"/"trace.json").exists())

    def test_outputs(self):
        for name in ["llama", "qwen2", "qwen", "qwen-ep", "dsv41"]:
            with self.subTest(model=name):
                stats = read(name, "coverage")
                proxy = name not in ("llama", "qwen2")
                self.assertEqual(stats["status"], "partial" if proxy else "captured")
                self.assertEqual(stats["proxy_calls"] > 0, proxy)
                ops = read(name, "operator_list")
                self.assertEqual(sum(x["calls"] for x in ops), stats["captured_fx_calls"])
                self.assertTrue(any(x["direct_meta"] is True for x in ops))
                graph = read(name, "execution_graph")
                for run in graph["runs"]:
                    known = set()
                    for node in run["nodes"]:
                        self.assertTrue(set(node["deps"]) <= known)
                        known.add(node["id"])
                lifetime = read(name, "tensor_lifecycle")
                self.assertTrue(all(t["created"] <= t["last_direct_use"] for t in lifetime))
                events = read(name, "trace")["traceEvents"]
                self.assertEqual(len({e["pid"] for e in events}), len(graph["runs"]))
                if name == "dsv41":
                    self.assertEqual(sum(e["name"].startswith("decoder.layer.") for e in events), 160)
                if name == "qwen":
                    self.assertEqual(stats["proxy_calls"], 2)


if __name__ == "__main__":
    unittest.main()
