import unittest


def make_trace(ops, deps):
    return dict(traceEvents=[dict(ph="X", cat="Operator", pid=1, ts=i, args=dict(
        layer="Layer 0", operator=op, graph_node=str(i), producers=list(map(str, deps[i])),
        tensor_inputs=[], tensor_outputs=dict(shape=[8], dtype="float32")))
        for i, op in enumerate(ops)])


class AlignmentTests(unittest.TestCase):
    def test_repeated_calls_and_gaps(self):
        from model_trace.operator_alignment import align
        a = make_trace("aaabb", [[], [], [], [2], [3]])
        b = make_trace("acbb", [[], [0], [1], [2]])
        report = align(a, b)
        self.assertFalse(report["strict"]["match"])
        self.assertEqual(report["aligned"], 3)
        self.assertEqual(report["same_direct_dependencies"], 2)
        self.assertEqual([r["candidate_index"] for r in report["reference"]
                          if r["candidate_index"] is not None], [0, 2, 3])
        b["traceEvents"][3]["args"]["layer"] = "Layer 1"
        self.assertEqual(align(a, b)["aligned"], 2)

    def test_meta_does_not_copy_reference_outputs(self):
        from model_trace.meta_audit import audit
        op = "aten.zeros.default"
        call = dict(args=[dict(kind="list", items=[9])], kwargs=dict(device=dict(kind="device", value="npu:0")))
        graph = dict(phase="prefill", query_len=9, runs=[dict(nodes=[
            dict(id="0", op=op, inputs=[], call=call)])])
        result = audit(graph, make_trace([op], [[]]))
        self.assertEqual(result["summary"], {"different": 1})
        self.assertEqual(result["rows"][0]["actual"], [[9], "float32"])

    def test_unsupported_entries_stay_visible(self):
        from model_trace.meta_audit import audit
        op = "triton.test"
        graph = dict(phase="prefill", query_len=8, runs=[dict(nodes=[dict(id="0", op=op, inputs=[])])])
        self.assertEqual(audit(graph, make_trace([op], [[]]))["summary"], {"unsupported": 1})

    def test_registered_fake_overload_without_device(self):
        import torch
        from model_trace.meta_audit import audit
        from model_trace.auto_trace import meta_status
        lib = torch.library.Library("test_meta_overload", "DEF")
        self.addCleanup(lib._destroy)
        lib.define("expand.rows(Tensor x, int count) -> Tensor")
        torch.library.register_fake("test_meta_overload::expand.rows", lambda x, count: x.new_empty((count,)), lib=lib)
        op = "test_meta_overload.expand.rows"
        self.assertTrue(meta_status(op))
        self.assertIsNone(meta_status("test_meta_overload.expand.default"))
        tensor = dict(tensor=dict(shape=[4], stride=[1], dtype="float32"))
        trace = make_trace([op], [[]])
        trace["traceEvents"][0]["args"]["tensor_inputs"] = [tensor]
        node = dict(id="0", op=op, inputs=[tensor], call=dict(args=[dict(edge=0), 8], kwargs={}))
        result = audit(dict(runs=[dict(nodes=[node])]), trace)
        self.assertEqual(result["summary"], {"matched": 1})

    def test_phase_positions(self):
        from model_trace.trace import inputs
        self.assertEqual(inputs(3, 7, "prefill")[1].tolist(), [7, 8, 9])
        self.assertEqual(inputs(3, 7, "decode")[1].tolist(), [7, 7, 7])
