import inspect
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from model_trace.recording.dispatch import DispatchRecorder
from model_trace.recording.native_call import begin, finish
from model_trace.vendor import plan


def example(x, *, target, scale=2):
    state = begin(recorder, inspect.currentframe(), "ops.demo.example", 0, folder)
    target.copy_(x * scale)
    finish(recorder, state, (target, None), folder)


def with_metadata(metadata):
    state = begin(recorder, inspect.currentframe(), "ops.demo.with_metadata", 0, folder)
    finish(recorder, state, metadata.indices[:metadata.size], folder)


class NativeCallTest(unittest.TestCase):
    def test_metadata_reads(self):
        global recorder, folder
        recorder = DispatchRecorder(torch.nn.Identity())
        meta = type("Metadata", (), {"__module__": "vllm.test"})()
        meta.indices, meta.size, meta.unused = torch.arange(4), 3, object()
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with_metadata(meta)
            node = recorder.graph_nodes[-1]
            self.assertFalse(node["missing"])
            fields = node["call"]["args"][0]["items"]["__model_trace_attributes__"]["items"]
            self.assertEqual(fields, {"indices": {"edge": 0}, "size": 3})

    def test_discovery(self):
        task = dict(device_row=True, name="K", parent=None,
                    scope={"MTNative": ["ops.x._helper", "ops.x.invoke", "ops.x.outer"]})
        self.assertEqual(plan({"tasks": [task, dict(task, parent=0)]}), {"ops.x.invoke": ["K"]})

    def test_snapshot_and_dependencies(self):
        global recorder, folder
        recorder = DispatchRecorder(torch.nn.Identity())
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            before = torch.arange(6).reshape(2, 3).T
            out = torch.zeros_like(before)
            example(before, target=out)
            node = recorder.graph_nodes[-1]
            self.assertEqual(node["call"]["writes"], [{"edge": 1}])
            self.assertEqual(node["inputs"][0]["tensor"]["stride"], [1, 3])
            self.assertEqual(node["op_context"]["results"], [node["op_context"]["changed"]["1"]])
            self.assertTrue((folder / node["op_context"]["results"][0]).is_file())
            with recorder:
                out.sum()
            self.assertIn("native0", recorder.graph_nodes[-1]["deps"])

    def test_metadata_only_no_snapshots(self):
        global recorder, folder
        from unittest.mock import patch
        recorder = DispatchRecorder(torch.nn.Identity())
        folder = None
        with patch("model_trace.recording.native_call.snapshot", side_effect=AssertionError):
            example(torch.ones(3), target=torch.zeros(3))
        node = recorder.graph_nodes[-1]
        self.assertEqual(node["op_context"]["mutation_tracking"], "unknown")
        self.assertFalse(any("control_id" in t for t in node["inputs"]))
        self.assertEqual(node["op_context"]["results"], [])
