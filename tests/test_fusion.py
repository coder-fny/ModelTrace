from decimal import Decimal
import unittest

from model_trace.fusion import overlaps, raw_intervals, verify


class FusionTests(unittest.TestCase):
    def test_raw_precision_and_identity(self):
        node = dict(id="k0", name="X", start="100.123", stream=53, task_id=6, device=dict(core="AI_CORE"))
        raw = [dict(ph="M", name="process_name", pid=5, args=dict(name="Ascend Hardware")),
               dict(ph="X", name="EVENT WAIT", pid=5, args={"Task Type": "EVENT WAIT"}),
               dict(ph="X", name="X", pid=5, tid=53, ts="100.123", dur="1.000001",
                    args={"Task Type": "AI_CORE", "Task Id": 6})]
        intervals, excluded = raw_intervals(raw, dict(nodes=[node]))
        self.assertEqual(intervals["k0"][1], Decimal("101.123001"))
        self.assertEqual(excluded, {"EVENT WAIT": 1})
        raw[-1]["name"] = "other"
        with self.assertRaises(ValueError):
            raw_intervals(raw, dict(nodes=[node]))

    def test_verify_detects_extra_and_missing_overlap(self):
        spans = {"a": (0, 2), "b": (1, 2), "c": (2, 3)}
        self.assertEqual(overlaps(spans), ({("a", "b")}, 2))
        nodes, events = [], []
        for i, (k, (start, end)) in enumerate(spans.items()):
            nodes.append(dict(id=k, name=k, operator_id=k, stream=i, task_id=i))
            events.append(dict(pid=1, tid=5+i, ph="X", ts=start, dur=end-start,
                               args=dict(device_node=k, physical_stream=i, graph_node=k,
                                         kernel=k, device=dict(task=i))))
        def check():
            return verify(dict(traceEvents=events), spans, dict(nodes=nodes))
        self.assertEqual(check()["displayed_overlaps"], 1)
        for width in (1, 3):
            events[0]["dur"] = width
            with self.assertRaises(ValueError):
                check()
