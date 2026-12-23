import unittest
import torch

from model_trace.virtual import VirtualGroup
from model_trace.runtime import Parallel


class VirtualTest(unittest.TestCase):
    def test_replicas(self):
        g = VirtualGroup(2, 1)
        x = torch.arange(6).reshape(2, 3)
        self.assertTrue(torch.equal(g.reduce_scatter(g.all_gather(x)), 2*x))
        self.assertEqual(g.all_to_all(x, [1, 1], [1, 2]).shape, (3, 3))
        with self.assertRaises(ValueError):
            g.reduce_scatter(x)
        with self.assertRaises(ValueError):
            g.all_to_all(x, [1, 0], [0, 0])

    def test_ep64(self):
        p = Parallel(dp=64, ep=64, rank=3)
        counts = p.scenario(4, 129, 384, 6)["route"]["expert_tokens"]
        g = VirtualGroup(64, 3)
        ids = g.local_ids(torch.zeros(4, 6, dtype=torch.int32), counts)
        self.assertEqual(sorted(ids.flatten().tolist()), sorted(list(range(18, 24))*4))
        with self.assertRaises(ValueError):
            g.local_ids(ids, [1])

    def test_rank_wrap_and_sparse_receives(self):
        p = Parallel(dp=128, ep=64, rank=127)
        route = p.scenario(1, 128, 384, 6)["route"]
        g = VirtualGroup(64, p.rank % p.ep)
        ids = g.local_ids(torch.zeros(1, 6, dtype=torch.int32), route["expert_tokens"])
        self.assertEqual(ids.tolist(), [list(range(378, 384))])
        self.assertEqual(sum(route["receive"]), ids.numel())

    def test_invalid_group(self):
        for size, rank in ((0, 0), (2, -1), (2, 2)):
            with self.assertRaises(ValueError):
                VirtualGroup(size, rank)


class RunnerShapesTest(unittest.TestCase):
    def test_routing_keeps_group_count_fixed(self):
        from model_trace.device_shapes import runner_shapes
        node = dict(op="npu.npu_moe_init_routing_v2.default",
                    inputs=[dict(tensor=dict(shape=s)) for s in ([6, 5120], [6, 6])],
                    output=[dict(shape=s) for s in ([36, 5120], [36], [6], [36])])
        rule = runner_shapes(node, 6, 6)
        self.assertEqual(rule["inputs"][1], ["B", 6])
        self.assertEqual(rule["outputs"], [["6B", 5120], ["6B"], [6], ["6B"]])

    def test_cache_capacity_is_not_batch(self):
        from model_trace.device_shapes import runner_shapes
        node = dict(op="_C_ascend.npu_sparse_flash_mla.default",
                    inputs=[dict(tensor=dict(shape=s)) for s in
                            ([4, 64, 512], [4096, 128, 1, 512], [4, 4], [5], [64], [1024])],
                    output=None)
        self.assertEqual(runner_shapes(node, 4, 6)["inputs"],
                         [["B", 64, 512], [4096, 128, 1, 512], ["B", 4], ["B+1"], [64], [1024]])
