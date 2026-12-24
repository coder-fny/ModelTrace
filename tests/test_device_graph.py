import random
import unittest
from itertools import combinations

from model_trace.device_graph import pack, build_graph


class DeviceGraphTests(unittest.TestCase):
    def test_reuse_and_touching_boundaries(self):
        base = 1798083319813635
        tasks = [dict(name="mm", physical_stream=s, kind="AI_CORE", scope={}, parent=None,
                      device_row=dict(stream=s, name="mm", start=f"{base}.{i:03}",
                                      duration_us="0.001", task=i)) for i, s in enumerate([3, 1, 2, 3])]
        tasks.append(dict(name="EVENT WAIT", kind="EVENT WAIT"))
        graph = build_graph(dict(tasks=tasks))
        self.assertEqual(graph["peak_concurrency"], 1)
        self.assertEqual(len(graph["nodes"]), 4)
        self.assertEqual(graph["edges"], [dict(source="k0", target="k3", type="stream_order")])

    def test_long_nested_kernel_and_peak_above_two(self):
        nodes = [dict(start=s, duration_us=d) for s,d in [(0,10),(1,2),(2,1),(4,2),(10,1)]]
        self.assertEqual(pack(nodes), 3)
        self.assertEqual([n["width"] for n in nodes], [2,1,1,1,1])
        self.assertEqual(nodes[-1]["lane"], 0)

    def test_exact_overlap_pairs(self):
        rng = random.Random(27)
        for _ in range(20):
            nodes = [dict(start=s, duration_us=rng.randint(1, 8))
                     for s in sorted(rng.choices(range(60), k=50))]
            peak = pack(nodes)
            self.assertEqual(peak, max(sum(n["start"] <= x < n["start"]+n["duration_us"]
                                           for n in nodes) for x in range(60)))
            for a,b in combinations(nodes, 2):
                concurrent = a["start"] + a["duration_us"] > b["start"]
                self.assertEqual(concurrent, a["step"] + a["width"] > b["step"])
                if concurrent:
                    self.assertNotEqual(a["lane"], b["lane"])
