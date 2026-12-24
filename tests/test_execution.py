"""Test the serialized contract, using a generated graph."""
import json
import unittest
from types import SimpleNamespace

import torch

from examples.op_model import build
from model_trace.cpu.capture import capture_forward
from model_trace.graph.execution import Identities, encode, execution_graph
from model_trace.cpu.report import render


class ExecutionTests(unittest.TestCase):
    def test_dispatch_releases_intermediates_without_recycling_ids(self):
        import gc
        import weakref
        from model_trace.recording.dispatch import DispatchRecorder

        recorder = DispatchRecorder(torch.nn.Identity())
        x = torch.ones(8)
        with recorder:
            y = x + 1
            z = y.view(2, 4)
            old = weakref.ref(y)
            storage = weakref.ref(y.untyped_storage())
            del y, z
            gc.collect()
            self.assertIsNone(old())
            self.assertIsNone(storage())
            w = x + 2
        first, view, last = recorder.nodes()
        self.assertEqual(first["output"]["storage_id"], view["output"]["storage_id"])
        self.assertIn(0, view["deps"])
        for key in ("storage_id", "tensor_id"):
            self.assertNotEqual(first["output"][key], last["output"][key])
        self.assertEqual(w.shape, x.shape)

    def test_contract(self):
        self.check_graph(json.loads(json.dumps(build(), allow_nan=False)))

    def check_graph(self, graph):
        self.assertEqual(graph["graph_version"], 1)
        views, balanced, skewed, missing = graph["runs"]
        schemas = graph["schema_table"]
        nodes = views["nodes"]

        def ops(name):
            return [n for n in nodes if n["op"] == name]

        for run in graph["runs"]:
            for n in run["nodes"]:
                if n["kind"] == "call_function":
                    ref = n["call"]["schema_ref"]
                    if ref is not None:
                        self.assertEqual(schemas[ref]["op"], n["op"])
                    else:
                        self.assertIn("schema_unavailable", [m["reason"] for m in n["missing"]])

        a, b = [n["inputs"][1]["tensor"] for n in ops("aten.mm.default")]
        self.assertEqual([a["stride"], b["stride"]], [[4, 1], [1, 4]])
        self.assertEqual(a["storage_id"], b["storage_id"])
        self.assertNotEqual(a["tensor_id"], b["tensor_id"])
        self.assertEqual([n["call"]["kwargs"]["alpha"] for n in ops("aten.add.Tensor")], [2, 3])
        cat, = ops("aten.cat.default")
        self.assertEqual(cat["call"]["args"], [dict(kind="list", items=[dict(edge=0), dict(edge=1)])])
        self.assertEqual(cat["inputs"][0]["tensor"]["tensor_id"], cat["inputs"][1]["tensor"]["tensor_id"])
        dim = schemas[cat["op"]]["arguments"][1]
        self.assertEqual((dim["name"], dim["has_default"], dim["default"]), ("dim", True, 0))
        slices = ops("aten.slice.Tensor")
        self.assertEqual(slices[-1]["call"]["args"][2:], [None, 3])
        view = next(n["output"] for n in slices if n["output"]["shape"] == [3, 2])
        self.assertEqual((view["stride"], view["storage_offset"]), ([4, 2], 4))
        self.assertEqual(view["storage_id"], nodes[0]["output"]["storage_id"])
        writer, = ops("aten.add.out")
        self.assertEqual(writer["call"]["writes"], [writer["call"]["kwargs"]["out"]])
        self.assertEqual(writer["inputs"][2]["tensor"], writer["output"])
        self.assertTrue(schemas[writer["op"]]["arguments"][-1]["alias"]["is_write"])
        self.assertIn(writer["id"], ops("aten.sin.default")[0]["deps"])
        split, = ops("aten.split.Tensor")
        self.assertEqual(split["call"]["returns"]["kind"], "list")
        self.assertEqual(ops("aten.max.dim")[0]["call"]["returns"]["kind"], "tuple")
        get = next(n for n in nodes if n["id"] == ops("aten.cos.default")[0]["inputs"][0]["id"])
        self.assertEqual(get["call"]["args"][1], 1)
        self.assertEqual(get["output"], split["output"][1])
        self.assertEqual(get["output"]["storage_id"], nodes[0]["output"]["storage_id"])
        inplace, = ops("aten._foreach_add_.Scalar")
        self.assertEqual(inplace["call"]["writes"], [dict(edge=0), dict(edge=1)])
        self.assertIsNone(inplace["call"]["returns"])
        lost = missing["nodes"][2]
        self.assertEqual(lost["call"]["returns"], dict(kind="unknown", value="not_captured"))
        self.assertIn(dict(path="call.returns", reason="not_captured"), lost["missing"])
        for run, counts in [(balanced, [8]*4), (skewed, [32, 0, 0, 0])]:
            gmm = run["nodes"][2]
            self.assertEqual(gmm["op_context"]["weight_axes"], "GNK")
            self.assertEqual(gmm["op_context"]["group_rows"], counts)
            self.assertEqual(sum(counts), gmm["output"]["shape"][0])
            self.assertEqual(len(counts), gmm["inputs"][1]["tensor"]["shape"][0])

    def test_metadata(self):
        ids, missing = Identities(), []
        self.assertEqual(ids.metadata(torch.empty(()), missing)["stride"], [])
        self.assertEqual(ids.metadata(torch.empty(1, 2).expand(0, 2), missing)["stride"], [0, 1])
        self.assertFalse(missing)
        sparse = ids.metadata(torch.empty(2, 2).to_sparse(), missing)
        self.assertIsNone(sparse["storage_id"])
        self.assertEqual({m["reason"] for m in missing}, {"unsupported_layout"})
        t = encode({"a": (None, True, torch.float32)}, "args", [])
        self.assertEqual(t, dict(kind="dict", items={"a": dict(kind="tuple", items=[
            None, True, dict(kind="dtype", value="float32")])}))

    def test_module_path(self):
        class Model(torch.nn.Module):
            def forward(self, x, y):
                return self.layers[0](x+y)

        model = Model()
        model.layers = torch.nn.ModuleList([torch.nn.ReLU()])
        nodes = capture_forward(model, torch.empty(2), torch.empty(2))
        relu = next(n for n in nodes if n["op"] == "aten.relu.default")
        self.assertEqual((relu["module"], relu["layer"]), ("layers.0", 0))
        self.assertFalse(model.layers[0]._forward_hooks)

    def test_communication(self):
        def forward(x, gate):
            local = torch.ops.model_trace.dispatch(x, gate, 4)
            return torch.ops.model_trace.combine(local, gate)

        schemas = {}
        nodes = capture_forward(forward, torch.empty(2, 4), torch.empty(2, 8),
                                schema_table=schemas)
        route = dict(send=[1, 1], receive=[1, 3])
        run = dict(rank=0, ep=2, route=route, nodes=nodes, context=128)
        graph = execution_graph(schemas, runs=[run], config=SimpleNamespace(num_experts_per_tok=1))
        dispatch, combine = [n["op_context"] for n in nodes if "op_context" in n]
        self.assertEqual(dispatch["send"], combine["receive"])
        self.assertEqual(combine["send"], [1, 3])
        self.assertEqual(dispatch["top_k"], 1)
        self.assertEqual(graph["runs"][0]["context"], 128)

    def test_legacy(self):
        graph = build()
        graph.pop("graph_version")
        for index, node in enumerate(graph["runs"][0]["nodes"]):
            node["index"] = index
        graph["runs"] = graph["runs"][:1]
        graph["runs"][0].update(parameter_bytes=0, estimates=dict(
            matmul_flops=0, logical_kv_bytes=0, remote_activation_send_bytes=0))
        self.assertNotIn("graph_version", graph)
        self.assertIn("aten.mm.default", render(graph))
