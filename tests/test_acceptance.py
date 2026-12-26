import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from model_trace.acceptance import compare, differences, device_rows, trace_inventory
from model_trace.graph.correlation import summarize


def kernel(name, stream=1):
    return dict(name=name, stream=stream, core="AI_CORE", op=name,
                input=["4,5120"], output=["4,1"])


class AcceptanceTests(unittest.TestCase):
    def test_shape_drift_on_second_call(self):
        x = kernel("mm")
        diff = differences([x, x], [x, dict(x, input=["8,5120"])])
        self.assertTrue(diff["global_order_equal"])
        self.assertEqual(diff["shape_changes"][0]["off_index"], 1)
        self.assertFalse(diff["streams"][1]["signatures_equal"])

    def test_concurrency_not_hidden(self):
        a, b = kernel("a"), kernel("b", 2)
        diff = differences([a, b], [b, a])
        self.assertFalse(diff["global_order_equal"])
        self.assertTrue(all(s["order_equal"] for s in diff["streams"].values()))
        self.assertEqual(diff["shape_changes"], [])
        self.assertEqual(len(diff["order_changes"]), 2)

    def test_replay_alignment_retains_original_indices(self):
        from examples.check_kernel_shapes import align_streams
        a = dict(kernel("mm"), task=1, start="1")
        b = dict(kernel("add", 2), task=2, start="2")
        c = dict(kernel("mm"), task=3, start="3", input=["8,5120"])
        index, moved = align_streams([a, b, c], [b, a, c])
        self.assertEqual(list(index.values()), [1, 0, 2])
        self.assertEqual(len(moved), 2)
        for bad in ([b, c, a], [b, a], [a, b, c, c]):
            with self.assertRaises(ValueError):
                align_streams([a, b, c], bad)

    def test_extra_and_missing(self):
        a, b = kernel("a"), kernel("b")
        diff = differences([a, b], [a, a])
        self.assertFalse(diff["same_types"])
        self.assertEqual(len(diff["count_changes"]), 2)
        self.assertEqual(diff["paired"], 1)

    def test_missing_shape_is_not_scalar(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "kernel_details.csv").write_text(
                'Name,Type,Accelerator Core,Stream ID,Task ID,Start Time(us),Input Shapes,Output Shapes\n'
                'K,K,AI_CORE,2,4,1000000000000000.002,"""""",N/A\n'
                'L,L,AI_CPU,2,2,1000000000000000.001,"4,3",4\n')
            rows = device_rows(p)
            self.assertEqual(rows[0]["name"], "L")
            self.assertEqual(rows[1]["input"], [""])
            self.assertEqual(len(differences(rows, rows)["shape_unavailable"]), 1)

    def test_baseline_cannot_contain_recorder_scopes(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "trace.json").write_text(json.dumps([dict(ph="X", name="MT/0/test")]))
            with self.assertRaisesRegex(ValueError, "instrumentation"):
                trace_inventory(p, [], False)

    def test_incomplete_device_export(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "trace.json").write_text(json.dumps([dict(ph="X", name="K", ts=1,
                args={"Task Type": "AI_CPU", "Physic Stream Id": 1, "Task Id": 2})]))
            with self.assertRaisesRegex(ValueError, "disagree"):
                trace_inventory(p, [], False)

    def test_incompatible_config(self):
        with TemporaryDirectory() as tmp:
            for mode in ("off", "on"):
                p = Path(tmp) / mode
                p.mkdir()
                (p / "audit.json").write_text(json.dumps(dict(mode=mode, config=mode)))
            with self.assertRaisesRegex(ValueError, "configurations"):
                compare(Path(tmp))

    def test_async_id_collision_requires_unique_launch_evidence(self):
        def event(ph, cat, ts, tid, **data):
            return dict(ph=ph, cat=cat, pid=1, tid=tid, ts=ts, dur=1, **data)
        events = []
        nodes = []
        for i, start in enumerate((1, 5)):
            nodes.append(dict(id=i, op="test"))
            events.extend([event("X", "cpu_op", start, 1, name=f"MT/{i}/test"),
                           event("s", "async_npu", start, 1, id=10),
                           event("s", "HostToDevice", start+1, 2, id=i),
                           event("f", "async_npu", 10, 3+i, id=10),
                           event("f", "HostToDevice", 10, 3+i, id=i),
                           event("X", "kernel", 10, 3+i, name="K",
                                 args={"Task Type": "AI_VECTOR_CORE"})])
        def owners():
            return {t["stream"]: t["parent"] for t in summarize(dict(nodes=nodes), events)["tasks"]}
        self.assertEqual(owners(), {3: 0, 4: 1})
        events.reverse()
        self.assertEqual(owners(), {3: 0, 4: 1})
        # Both origins now precede both launches. No unique mapping exists.
        next(e for e in events if e["cat"] == "HostToDevice" and e["ts"] == 2)["ts"] = 7
        self.assertEqual(owners(), {3: None, 4: None})

    def test_one_to_many_flow_and_ambiguous_flow(self):
        def event(ph, cat, ts, tid, **data):
            return dict(ph=ph, cat=cat, pid=1, tid=tid, ts=ts, dur=1, **data)
        events = [event("X", "cpu_op", 1, 1, name="MT/0/test"),
                  event("s", "async_npu", 1, 1, id=3),
                  event("f", "async_npu", 6, 2, id=3)]
        for i in (6, 7, 8):
            events.extend([event("f", "HostToDevice", i, 2, id=7),
                           event("X", "kernel", i, 2, name="K",
                                 args={"Task Type": "AI_CPU", "connection_id": 5})])
        data = dict(nodes=[dict(id=0, op="test")])
        tasks = summarize(data, events)["tasks"]
        self.assertEqual([t["parent"] for t in tasks], [0, 0, 0])
        self.assertIn("link", tasks[1]["scope"])
        events += [event("s", "async_npu", 4, 1, id=4), event("f", "async_npu", 7, 2, id=4)]
        self.assertIsNone(summarize(data, events)["tasks"][2]["parent"])

    def test_composite_requires_unique_child_evidence(self):
        def event(name, ts, dur, **args):
            return dict(ph="X", pid=1, tid=1, ts=ts, dur=dur, name=name, cat="cpu_op", args=args)

        events = [event("MT/0/child", 2, 1),
                  event("vendor::wrapper", 1, 9, **{"Input Dims": "4,4"}),
                  event("Node@launch", 5, 1, connection_id=10),
                  event("kernel", 12, 1, **{"Task Type": "MIX_AIC", "connection_id": 10})]
        data = dict(nodes=[dict(id=0, op="child", composite_id=0)],
                    composites=[dict(id=0, op="vendor.wrapper.default", parent=None)])
        task, = summarize(data, events)["tasks"]
        self.assertEqual(task["scope"]["composite_id"], 0)
        self.assertIsNone(task["parent"])
        events[2]["ts"] = 2.5
        task, = summarize(data, events)["tasks"]
        self.assertEqual(task["parent"], 0)
        self.assertNotIn("composite_id", task["scope"])
        events[2]["ts"] = 5
        data["composites"].append(dict(id=1, op="vendor.wrapper.default", parent=None))
        data["nodes"].append(dict(id=1, op="child", composite_id=1))
        events.append(event("MT/1/child", 7, 1))
        task, = summarize(data, events)["tasks"]
        self.assertNotIn("composite_id", task["scope"])
