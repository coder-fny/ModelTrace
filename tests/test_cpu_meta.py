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
        result = audit(graph, make_trace([op], [[]]), {})
        self.assertEqual(result["summary"], {"different": 1})
        self.assertEqual(result["rows"][0]["actual"], [[9], "float32"])

    def test_unsupported_entries_stay_visible(self):
        from model_trace.meta_audit import audit
        op = "triton.test"
        graph = dict(phase="prefill", query_len=8, runs=[dict(nodes=[dict(id="0", op=op, inputs=[])])])
        self.assertEqual(audit(graph, make_trace([op], [[]]), {})["summary"], {"unsupported": 1})
