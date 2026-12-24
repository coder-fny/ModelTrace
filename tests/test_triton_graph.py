import unittest
from types import SimpleNamespace

import torch
from model_trace.recording.dispatch import DispatchRecorder
from model_trace.recording.triton_graph import finish, record
from model_trace.recording.controls import ControlCapture
from model_trace.recording.relocation import track


def kernel(name, params):
    fn = SimpleNamespace(__name__=name, __module__="test")
    return SimpleNamespace(fn=fn, arg_names=list(params), constexprs=[], src="test")


def compiled(indirect):
    ir = "tt.func public @test(%output_ptr: !tt.ptr<i64>) {\n"
    if indirect:
        ir += "%a = tt.load %output_ptr\n%p = tt.int_to_ptr %a\ntt.store %p, %v"
    else:
        ir += "tt.store %output_ptr, %v"
    return SimpleNamespace(asm={"ttir": ir + "\n}"})


class TritonGraphTest(unittest.TestCase):
    def test_order_and_writes(self):
        rec = DispatchRecorder(torch.nn.Module())
        x = torch.tensor([1, 4], dtype=torch.int32)
        with rec:
            t = x + 1
        params = dict(output_ptr=t, MULTI_GROUP=False)
        node = record(rec, kernel("arbitrary", params), 0, 0, params, {}, [1])
        finish(rec, node, compiled(False))
        with rec:
            t.clone()
        nodes = [n for n in rec.graph_nodes if n["kind"] == "call_function"]
        self.assertIn("op0", nodes[1]["deps"])
        self.assertIn("triton0", nodes[2]["deps"])
        self.assertEqual(nodes[1]["call"]["writes"], [{"edge": 0}])
        self.assertEqual(nodes[1]["op_context"]["grid"], [1])

    def test_pointer_identity_and_distinct_variants(self):
        rec = DispatchRecorder(torch.nn.Module())
        rec.controls = ControlCapture()
        target = torch.zeros(3, dtype=torch.int32)
        with track() as rec.allocations:
            table = torch.tensor([target.data_ptr()])
        for idx in (0, 1):
            params = dict(output_ptr=table if idx else target,
                          MULTI_GROUP=bool(idx))
            node = record(rec, kernel("_apply_write_kernel", params), idx, 0, params, {}, [1])
            finish(rec, node, compiled(idx))
            self.assertEqual(node["call"]["reads"], [{"edge": 0}] if idx else [])
        self.assertEqual(len(rec.schemas), 2)
        node = rec.graph_nodes[-1]
        self.assertEqual(node["call"]["writes"], [{"edge": 1}])
        self.assertEqual(node["op_context"]["tables"], {"output_ptr": 2})
        self.assertNotIn(node["inputs"][0], [a for a, _ in rec.controls.pending])
        self.assertIn("triton0", node["deps"])

    def test_unknown_kernel_reports_missing_effects(self):
        rec = DispatchRecorder(torch.nn.Module())
        node = record(rec, kernel("unknown", {}), 0, 0, {}, {}, [1])
        finish(rec, node, None)
        self.assertEqual(rec.graph_nodes[-1]["missing"][0]["path"], "call.writes")

    def test_unbound_table_is_incomplete_and_not_serialized(self):
        rec = DispatchRecorder(torch.nn.Module())
        rec.controls = ControlCapture()
        params = dict(output_ptr=torch.tensor([1234], dtype=torch.int64))
        node = record(rec, kernel("arbitrary", params), 0, 0, params, {}, [1])
        finish(rec, node, compiled(True))
        self.assertEqual(node["call"]["writes"], [])
        self.assertEqual(node["missing"][0]["reason"], "unresolved_ttir_target")
        self.assertFalse(rec.controls.pending)
