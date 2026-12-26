"""No NPU required. Test eager dispatcher capture and profiler correlation."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from examples._trace import compact_events
from model_trace.recording.dispatch import DispatchRecorder
from model_trace.view.chrome import profile
from model_trace.trace_view import build
from model_trace.graph.correlation import summarize


class AscendTests(unittest.TestCase):
    def test_compact_diagnostics(self):
        compact = profile([dict(tokens=1, tasks=[])])
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            default = folder / "trace_view.json"
            default.write_text(json.dumps(compact))
            self.assertEqual(compact_events(folder), compact["traceEvents"])
            for label in ("Modules", "Operators"):
                other = dict(ph="M", tid=3, name="thread_name", args=dict(name=label))
                default.write_text(json.dumps(dict(traceEvents=[other])))
                with self.assertRaisesRegex(ValueError, "--compact"):
                    compact_events(folder)
            (folder / "trace_compact.json").write_text(json.dumps(compact))
            self.assertEqual(compact_events(folder), compact["traceEvents"])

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

    def test_native_graph(self):
        rec = DispatchRecorder(torch.nn.Identity())
        x, y = torch.randn(4, 4), torch.randn(4, 4)
        with rec:
            z = torch.empty_like(x)
            view = z.t()
            torch.add(x, y, out=z)
            view.sin()
            torch.add(x, x, alpha=3)
            torch.cat([x, x])
            x[1:, ::2]
            x.split(2)
            torch._foreach_add_([x, y], 1)
            x.transpose_(0, 1)
        known = set()
        ops = {}
        for node in rec.graph_nodes:
            self.assertTrue(set(node["deps"]) <= known)
            known.add(node["id"])
            if node["kind"] == "call_function":
                ops[node["op"]] = node
                self.assertIn(node["call"]["schema_ref"], rec.schemas)
                self.assertEqual(node["op"], rec.nodes()[node["dispatch_id"]]["op"])
        writer = ops["aten.add.out"]
        self.assertEqual(writer["call"]["writes"], [dict(edge=2)])
        self.assertEqual(writer["output"], writer["inputs"][2]["tensor"])
        self.assertIn(writer["id"], ops["aten.sin.default"]["deps"])
        self.assertEqual(ops["aten.add.Tensor"]["call"]["kwargs"], dict(alpha=3))
        cat = ops["aten.cat.default"]
        self.assertEqual(cat["inputs"][0], cat["inputs"][1])
        self.assertEqual(cat["call"]["args"][0]["items"], [dict(edge=0), dict(edge=1)])
        self.assertEqual(ops["aten.slice.Tensor"]["output"]["storage_offset"], 4)
        self.assertEqual(ops["aten.split.Tensor"]["call"]["returns"]["kind"], "list")
        foreach = ops["aten._foreach_add_.Scalar"]["call"]
        self.assertEqual(foreach["writes"], [dict(edge=0), dict(edge=1)])
        self.assertIsNone(foreach["returns"])
        transpose = ops["aten.transpose_.default"]
        self.assertEqual(transpose["inputs"][0]["tensor"]["stride"], [4, 1])
        self.assertEqual(transpose["output"]["stride"], [1, 4])
        json.dumps(rec.graph_nodes, allow_nan=False)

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
            self.assertFalse((path / "trace_view.html").exists())
            self.assertTrue(json.loads((path / "trace_view.json").read_text())["traceEvents"])
            # HTML export is still available when explicitly requested.
            from model_trace.trace_view import combine
            combine([path], path / "custom.html")
            self.assertEqual((path / "custom.html").read_text().count("</script>"), 1)

    def test_batch_axis_and_cache(self):
        from model_trace.graph.device_shapes import project, symbolic
        task = dict(launch="npu::npu_fused_infer_attention_score",
                    inputs=[[4, 4, 64], [8, 128, 128], [8, 128, 128], [4, 2]])
        rule = symbolic(task, 4)
        self.assertEqual(project(rule["inputs"], 64),
                         [[64, 4, 64], [128, 128, 128], [128, 128, 128], [64, 2]])
        self.assertEqual(project(rule["outputs"], 1), [[1, 4, 64]])
        self.assertEqual(task["inputs"][0], [4, 4, 64])
        task = dict(launch="aten::matmul", inputs=[[64, 64], [64, 256]])
        self.assertEqual(project(symbolic(task, 64)["inputs"], 4), [[4, 64], [64, 256]])
        self.assertIsNone(symbolic(dict(launch="unknown", inputs=[]), 4))

    def test_flash_group_rows_and_hc(self):
        from model_trace.graph.device_shapes import dispatch_shapes, project
        node = dict(op="npu.npu_grouped_matmul.default",
                    inputs=[dict(tensor=dict(shape=s)) for s in
                            ([24, 5120], [6, 5120, 4608], [6])],
                    output=[dict(shape=[24, 4608])])
        rule = dispatch_shapes(node, 4, 6)
        self.assertEqual(project(rule["inputs"], 64), [[384, 5120], [6, 5120, 4608], [6]])
        self.assertEqual(project(rule["outputs"], 1), [[6, 4608]])
        post = dict(op="_C_ascend.npu_hc_post.default",
                    inputs=[dict(tensor=dict(shape=[1, 4, 4, 5120]))],
                    output=dict(shape=[1, 4, 4, 5120]))
        self.assertEqual(dispatch_shapes(post, 4, 6)["outputs"], [[1, "B", 4, 5120]])

    def test_sparse_cache_axes(self):
        from model_trace.graph.device_shapes import dispatch_shapes, project
        def node(op, shapes):
            return dict(op=op, inputs=[dict(tensor=dict(shape=s)) for s in shapes], output=None)
        ring = node("flash_trace.pool.default", [[4,512], [4,512], [5,32,1024], [5,4], [4,512]])
        rule = dispatch_shapes(ring, 4, 6)
        self.assertEqual(project(rule["outputs"], 64), [[65,32,1024], [64,512]])
        self.assertEqual(project(rule["inputs"], 1)[3], [5,1])
        mla = node("_C_ascend.npu_sparse_flash_mla.default",
                   [[64,64,512], [128,128,1,512], [64,2], [65], [64], [64], [1024]])
        self.assertEqual(project(dispatch_shapes(mla, 64, 6)["inputs"], 4),
                         [[4,64,512], [8,128,1,512], [4,2], [5], [4], [64], [1024]])

    def test_device_views(self):
        from model_trace.demo import synthetic_case, demo_graph
        names = {None: "trace_view.json", "compact": "trace_compact.json", "streams": "trace_streams.json"}
        for view in (*names, "all"):
            with self.subTest(view=view), tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                case = dict(synthetic_case(), runner="NPUModelRunner")
                (folder / "execution_graph.json").write_text(json.dumps(demo_graph(case)))
                with patch("model_trace.trace_view.load_case", return_value=case):
                    build(folder, view=view)
                expected = set(names.values()) if view == "all" else {names[view]}
                self.assertEqual({p.name for p in folder.iterdir()},
                                 expected | {"device_graph.json", "execution_graph.json"})
                if view in ("compact", "all"):
                    kernels = [e for e in compact_events(folder) if e["ph"] == "X" and e["tid"] == 3]
                    self.assertEqual([(e["ts"], e["dur"]) for e in kernels], [(i, 1) for i in range(6)])
