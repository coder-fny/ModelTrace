import base64
import json
from pathlib import Path
import tempfile
import unittest
import zlib

import torch

from model_trace.recording.controls import ControlCapture
from model_trace.recording.dispatch import DispatchRecorder


class ControlTests(unittest.TestCase):
    def test_drop_write_only_snapshot_and_refund_budget(self):
        capture = ControlCapture(budget=8)
        x = torch.ones(2, dtype=torch.int32)
        first, second = {}, {}
        capture.observe(first, x, None)
        capture.observe(second, x, None)
        self.assertIn("control_skipped", second)
        capture.discard_output(second)
        capture.discard_output(first)
        self.assertNotIn("control_skipped", second)
        self.assertEqual(capture.remaining, 8)
        self.assertEqual(capture.pending, [])

    def test_registered_integer_weight_is_not_an_index(self):
        model = torch.nn.Module()
        model.register_parameter("weight", torch.nn.Parameter(
            torch.ones(4, 2, dtype=torch.int32), requires_grad=False))
        rec = DispatchRecorder(model)
        rec.controls = ControlCapture()
        index = torch.tensor([0, 2])
        with rec:
            torch.ops.aten.embedding.default(model.weight, index)
        weight, lookup = rec.graph_nodes[-1]["inputs"]
        self.assertEqual(weight["data_role"], "integer_weight")
        self.assertNotIn("data_role", lookup)
        self.assertEqual(len(rec.controls.pending), 1)
        self.assertIs(rec.controls.pending[0][0], lookup)

    def test_before_mutation_and_content_reuse(self):
        rec = DispatchRecorder(torch.nn.Module())
        rec.controls = ControlCapture()
        x = torch.tensor([3, 7], dtype=torch.int32)
        with rec:
            x.add_(1)
            x.clone()
            x.clone()
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "tensor_values.json"
            rec.controls.export(path)
            data = json.loads(path.read_text())
        keys = [n["inputs"][0]["control_id"] for n in rec.graph_nodes if n["kind"] == "call_function"]
        self.assertEqual(keys[1], keys[2])
        self.assertNotEqual(keys[0], keys[1])
        raw = zlib.decompress(base64.b64decode(data["blobs"][keys[0]]))
        self.assertEqual(raw, torch.tensor([3, 7], dtype=torch.int32).numpy().tobytes())

    def test_npu_reuse_requires_same_view_and_write_generation(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        capture = ControlCapture(budget=32)
        tensor = Mock(device=SimpleNamespace(type="npu"), dtype=torch.int32, layout=torch.strided)
        tensor.is_neg.return_value = tensor.is_conj.return_value = False
        tensor.is_inference.return_value = True
        tensor.numel.return_value = 1
        tensor.element_size.return_value = 4
        arg = SimpleNamespace(name="ids", is_out=False, alias_info=None)
        def observe(offset=0, writer=None):
            edge = dict(tensor=dict(storage_id="s0", dtype="int32", storage_offset=offset,
                                    shape=[1], stride=[1]))
            capture.observe(edge, tensor, arg, writer=writer)
        observe()
        observe()
        observe(1)
        observe(writer="op3")
        capture.invalidate()
        observe(writer="op3")
        self.assertEqual(capture.reused, 1)
        self.assertEqual(tensor.detach.return_value.clone.call_count, 4)
        self.assertEqual(capture.remaining, 16)

    def test_limit_and_float(self):
        capture = ControlCapture(budget=4)
        a, b, c = {}, {}, {}
        capture.observe(a, torch.ones(1, dtype=torch.int32), None)
        capture.observe(b, torch.ones(1, dtype=torch.int32), None)
        capture.observe(c, torch.ones(8), None)
        self.assertIn("control_skipped", b)
        self.assertEqual(c, {"device_type": "cpu"})
        self.assertEqual(len(capture.pending), 1)
