"""Regression checks for the bundled example reports."""
import json
import unittest
from pathlib import Path


class ExampleTests(unittest.TestCase):
    def load(self, name):
        return json.loads((Path(__file__).parent / "fixtures" / (name + ".json")).read_text(encoding="utf8"))["runs"]

    def test_dag(self):
        for run in self.load("graph") + self.load("llama"):
            ids = set()
            for node in run["nodes"]:
                self.assertNotIn(node["id"], ids)
                self.assertTrue(set(node["deps"]) <= ids)
                ids.add(node["id"])
            self.assertEqual(run["nodes"][-1]["kind"], "output")

    def test_ep(self):
        a, b, c, d = self.load("graph")
        for x, y in [(a, b), (c, d)]:
            self.assertEqual([x["ep"], y["ep"]], [8, 64])
            self.assertEqual(x["estimates"]["matmul_flops"], y["estimates"]["matmul_flops"])
            self.assertEqual(x["parameter_bytes"] - y["parameter_bytes"], 28*2*3*128*256*2)
            for run in (x, y):
                n = run["tokens"]
                for values in run["route"].values():
                    self.assertEqual(sum(values), n * 8)
                self.assertEqual(run["estimates"]["logical_kv_bytes"], n*129*2*2*2*64*2)
                groups = [z for z in run["nodes"] if z["op"] == "model_trace.grouped_mm.default"]
                self.assertEqual(len(groups), 4)
                self.assertEqual(groups[0]["inputs"][1]["tensor"]["shape"], [256//run["ep"], 256, 256])

    def test_profile(self):
        events = json.loads((Path(__file__).parent / "fixtures" / "trace.json").read_text())["traceEvents"]
        scopes = [e for e in events if e.get("cat") == "scope" and "tokens" in e["args"]]
        self.assertEqual(len(scopes), 4)
        self.assertEqual(len({s["tid"] for s in scopes}), 4)
        for pid, run in enumerate(self.load("graph"), 1):
            scope, = [s for s in scopes if s["pid"] == pid]
            self.assertEqual(scope["ts"], 0)
            self.assertEqual(scope["args"]["ep"], run["ep"])
            self.assertEqual(scope["args"]["tokens"], run["tokens"])
            ops = [e for e in events if e["pid"] == pid and e.get("cat") == "model_op"]
            self.assertTrue(all(e["dur"] >= 0 and 0 <= e["ts"] < scope["dur"] for e in ops))
            gmm = [e for e in ops if e["name"] == "model_trace::grouped_mm"]
            self.assertEqual(gmm[0]["args"]["Input Dims"][1][0], 256 // run["ep"])

    def test_static_timelines(self):
        for file, tracks, count in [("trace", 4, 2), ("llama.trace", 1, 2), ("dsv41.trace", 4, 40)]:
            data = json.loads((Path(__file__).parent / "fixtures" / (file + ".json")).read_text(encoding="utf8"))
            self.assertIn("Static", data["timing"])
            sequences = []
            for pid in range(1, tracks + 1):
                events = [e for e in data["traceEvents"] if e["pid"] == pid and e["ph"] == "X"]
                self.assertFalse(any(e["name"].startswith("Python") for e in events))
                ops = [e for e in events if e["cat"] == "model_op"]
                self.assertTrue(all(e["dur"] == 1 for e in ops))
                self.assertEqual([e["ts"] for e in ops], list(range(events[0]["dur"])))
                layers = [e for e in events if e["name"].startswith("decoder.layer.")]
                self.assertEqual(len(layers), count)
                if count == 40:
                    self.assertEqual([e["dur"] for e in layers], [18] + [19]*39)
                sequences.append([e["name"] for e in ops])
            self.assertTrue(all(seq == sequences[0] for seq in sequences))

    def test_dense(self):
        run, = self.load("llama")
        self.assertFalse(run["route"])
        self.assertTrue(all(z["origin"] == "cpu_fx" for z in run["nodes"]))
        self.assertEqual(run["estimates"]["remote_activation_send_bytes"], 0)


if __name__ == "__main__":
    unittest.main()
