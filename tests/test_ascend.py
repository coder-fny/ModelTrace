"""No NPU required. Test eager dispatcher capture and profiler correlation."""
import json
import tempfile
import unittest
from pathlib import Path

import torch

from model_trace.dispatch import DispatchRecorder
from model_trace.trace_view import build, summarize


class AscendTests(unittest.TestCase):
    def test_dispatch(self):
        layer = torch.nn.Linear(4, 8, bias=False)
        rec = DispatchRecorder(layer)
        x = torch.ones(2, 4)
        with rec.layers([layer]), rec, torch.no_grad():
            y = layer(x)
            z = y.view(-1)
            y.add_(1)
            z.sin()
        nodes = rec.nodes()
        self.assertEqual(nodes[0]["layer"], "Layer 0")
        self.assertIn("weight", nodes[0]["weights"])
        self.assertEqual(nodes[-2]["writes"][0]["tensor"]["shape"], [2, 8])
        self.assertIn(nodes[-2]["id"], nodes[-1]["deps"])
        self.assertEqual(nodes[-1]["layer"], "Output")
        self.assertFalse(layer._forward_hooks)
        json.dumps(nodes)

    def test_flow(self):
        data = dict(nodes=[dict(id=0, op="npu.example")])
        host = dict(pid=1, tid=8, ts="1798008754705858.704")
        device = dict(pid=2, tid=9, ts="1798008754705859.705")
        trace = [dict(**host, ph="X", dur=.5, name="MT/0/npu.example"),
                 dict(**host, ph="s", cat="async_npu", id=7),
                 dict(**device, ph="f", cat="async_npu", id=7),
                 dict(**device, ph="X", dur=.2, name="</script>", args={"Task Type": "KERNEL"})]
        task, = summarize(data, trace)["tasks"]
        self.assertEqual(task["ts"], 1.001)
        self.assertEqual(task["parent"], 0)
        with self.assertRaises(ValueError):
            summarize(data, trace[:-1])
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            (path / "dispatch.json").write_text(json.dumps(data))
            (path / "trace.json").write_text(json.dumps(trace))
            build(path)
            self.assertEqual((path / "trace_view.html").read_text().count("</script>"), 1)
