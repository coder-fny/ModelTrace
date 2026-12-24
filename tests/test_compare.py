import unittest
from unittest.mock import patch

from model_trace.view.compare import compare


class ComparisonTests(unittest.TestCase):
    def test_combined_tracks_and_flow_ids(self):
        def actual(cases):
            return dict(traceEvents=[
                dict(ph="M", name="thread_name", tid=4, pid=1, args={"name": "Kernel 1"}),
                *[dict(ph="X", tid=4, pid=1, ts=i, dur=1, args=dict(layer="Layer 0"))
                  for i in (0, 1)],
                *[dict(ph=ph, tid=4, pid=1, id=1, ts=i) for i, ph in enumerate("sf")]])

        def ideal(cases, by_layer):
            return dict(ideal=[dict(pid=1, group="Layer 0", steps=2, lanes=1)],
                        traceEvents=[
                            *[dict(ph="X", tid=1, pid=1, ts=i*10, dur=8, args=dict(simulated=False))
                              for i in (0, 1)],
                            *[dict(ph=ph, tid=1, pid=1, id=1, ts=i*10) for i, ph in enumerate("sf")]])

        with patch("model_trace.view.compare.multistream", actual), patch("model_trace.view.compare.connect"), \
                patch("model_trace.view.compare.ideal_trace", ideal):
            result = compare([dict(parallel=dict(phase=p)) for p in ("prefill", "decode")])
        events = result["traceEvents"]
        self.assertEqual([e["id"] for e in events if e["ph"] == "s"], [1, 2, 3, 4])
        self.assertEqual({e["args"]["name"] for e in events if e.get("name") == "thread_name"},
                         {"Phase", "Layers", "Modules 1", "Kernel 1", "Operators 1"})
        self.assertNotIn("candidates", result)
        endpoints = {(e["pid"], e["tid"], e["ts"]) for e in events if e["ph"] == "X"}
        self.assertEqual(len(endpoints), 22)
        self.assertEqual([e["args"]["name"] for e in events if e.get("name") == "process_name"],
                         ["01 实际执行流 · Actual", "02 理想数据流 · Ideal"])
        for pid in (1, 2):
            phases = [e for e in events if e["pid"] == pid and e.get("cat") == "Phase"]
            self.assertEqual([e["args"]["phase"] for e in phases], ["prefill", "decode"])
            self.assertLess(phases[0]["ts"] + phases[0]["dur"], phases[1]["ts"])
        for e in events:
            if e["ph"] in ("s", "f"):
                self.assertIn((e["pid"], e["tid"], e["ts"]), endpoints)

    def test_matching_operators_do_not_create_flows(self):
        from model_trace.view.linked import match_ids
        events = [dict(pid=pid, ph="X", cat="Operator", name="linear",
                       args=dict(case_index=i, graph_node="op1"))
                  for i in (1, 2) for pid in (1, 2)]
        events[0]["args"] = dict(case_index=1, concurrent=[dict(graph_node="op1"), dict(graph_node="op2")])
        match_ids(dict(traceEvents=events))
        self.assertEqual(len(events), 4)
        self.assertEqual([e["args"]["match_id"] for e in events],
                         [["1/op1", "1/op2"], ["1/op1"], ["2/op1"], ["2/op1"]])

    def test_one_match_line_per_invocation(self):
        from model_trace.view.linked import match_lines
        events = []
        for case in (1, 2):
            for pid, ts in [(1, 0), (1, 1), (2, 2)]:
                args = dict(case_index=case, graph_node="a")
                if not ts:
                    args = dict(case_index=case, concurrent=[args, dict(graph_node="b")])
                events.append(dict(ph="X", cat="Operator", pid=pid, tid=4, ts=ts+case*10, args=args))
        match_lines(dict(traceEvents=events))
        self.assertEqual([(e["pid"], e["ts"]) for e in events[6:]],
                         [(1, 11), (2, 12), (1, 21), (2, 22)])
