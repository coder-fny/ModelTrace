import unittest

from model_trace.view.dataflow import project, connect


def call(key, *inputs, writes=(), reads=None, extra=()):
    args = {"writes": [{"edge": i} for i in writes]}
    if reads is not None:
        args["reads"] = [{"edge": i} for i in reads]
    return dict(id=key, call=args, deps=[i for i, _ in inputs]+list(extra),
                inputs=[dict(id=i, tensor=dict(storage_id=s, tensor_id=i)) for i,s in inputs])


class FlowTests(unittest.TestCase):
    def test_fork_through_hidden_call(self):
        calls = [call("a"), call("view", ("a","s")), call("b", ("view","s")),
                 call("c", ("view","s")), call("d", ("c","z"), ("c","z"))]
        edges = project(calls, {"a","b","c","d"})
        self.assertEqual(set(edges), {("a","b"), ("a","c"), ("c","d")})
        self.assertEqual(edges["a","b"][0]["via"], ["view"])
        self.assertEqual(len(edges["c","d"]), 2)

    def test_indirect_write_and_read_mask(self):
        calls = [call("a"), call("write", ("a","s"), writes=[0], reads=[]),
                 call("read", ("a","s"), extra=["write"])]
        edges = project(calls, {"a","write","read"})
        self.assertNotIn(("a","write"), edges)
        self.assertEqual(edges["write","read"][0]["kind"], "storage_write")

    def test_multiple_tasks_focus_and_phase_boundaries(self):
        case = dict(flow_calls=[call("a"), call("b", ("a","s")), call("c", ("b","t"))])
        trace = dict(traceEvents=[dict(ph="X", pid=p, tid=i%2, cat="NPU", ts=i, dur=1,
                                       args=dict(graph_node=k))
                                  for p in (1,2) for i,k in enumerate("aabc")])
        connect(trace, [case,case], "a")
        arrows = trace["traceEvents"][8:]
        self.assertEqual([e["id"] for e in arrows], [1,1,2,2])
        self.assertEqual([e["ts"] for e in arrows[:2]], [1, 2])
        self.assertEqual([e["ph"] for e in arrows[:2]], ["s","f"])

    def test_lane_spacing_preserves_flow_endpoints(self):
        from model_trace.view.dataflow import space_lanes
        events = [dict(pid=pid, tid=tid, ph=ph, name="flow", ts=t)
                  for t, (pid, tid, ph) in enumerate([
                      (1, 4, "s"), (1, 5, "X"), (1, 5, "f"), (2, 4, "X")])]
        trace = dict(traceEvents=events)
        space_lanes(trace, 0)
        self.assertEqual(len(events), 4)
        space_lanes(trace)
        self.assertEqual([(e["tid"], e["ts"]) for e in events if e["ph"] != "M" and e.get("cat") != "Layout"],
                         [(4, 0), (9, 1), (9, 2), (4, 3)])
        self.assertEqual([(e["pid"], e["tid"]) for e in events if e.get("cat") == "Layout"],
                         [(1, i) for i in range(5, 9)])

    def test_ideal_fork_join(self):
        from model_trace.view.ideal import schedule
        parents = dict(a=[], b=["a"], c=["a"], d=["b", "c"], e=["d"])
        step, lane = schedule(parents)
        self.assertEqual(step, dict(a=0, b=1, c=1, d=2, e=3))
        self.assertNotEqual(lane["b"], lane["c"])
        self.assertEqual(lane["a"], lane["d"])
        self.assertEqual(lane["d"], lane["e"])

    def test_no_false_contiguous_chain(self):
        from model_trace.view.ideal import schedule
        _, lane = schedule(dict(a=[], b=[], c=["a"], d=["a"]))
        self.assertNotIn(lane["b"], (lane["c"], lane["d"]))
