import unittest
import torch

from model_trace.parallel.virtual import VirtualGroup, DataGroup
from model_trace.parallel.runtime import Parallel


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

    def test_direct_dp_metadata_sum(self):
        from unittest.mock import patch
        import torch.distributed as dist
        dp = DataGroup(4, 2)
        info = torch.zeros(2, 4, dtype=torch.int32)
        info[:, 2] = torch.tensor([1, 512])
        with patch.object(dist, "all_reduce") as original:
            with dp.cpu_collectives():
                dist.all_reduce(info, group=dp.cpu_group)
                self.assertEqual(info.tolist(), [[1]*4, [512]*4])
                with self.assertRaises(NotImplementedError):
                    dist.all_reduce(info, group=dp.cpu_group, async_op=True)
                dist.all_reduce(info, group=None)
                original.assert_called_once()
            self.assertIs(dist.all_reduce, original)

    def test_ep64(self):
        p = Parallel(dp=64, ep=64, rank=3)
        native = p.scenario(4, 129, 384, 6, native=True)
        self.assertEqual(native["ep_rank"], 3)
        self.assertNotIn("route", native)

    def test_native_rank_includes_tp(self):
        p = Parallel(tp=2, tp_rank=1, dp=32, ep=64, rank=3)
        self.assertEqual(p.scenario(4, 129, 256, 8, native=True)["ep_rank"], 7)
        with self.assertRaises(ValueError):
            Parallel(tp=2, dp=64, ep=64).scenario(4, 129, 256, 8, native=True)

    def test_rank_wrap_and_sparse_receives(self):
        p = Parallel(dp=128, ep=64, rank=127)
        route = p.scenario(1, 128, 384, 6)["route"]
        self.assertEqual(route["expert_tokens"], [1]*6)
        self.assertEqual(sum(route["receive"]), 6)

    def test_invalid_group(self):
        for size, rank in ((0, 0), (2, -1), (2, 2)):
            with self.assertRaises(ValueError):
                VirtualGroup(size, rank)


class RunnerShapesTest(unittest.TestCase):
    def test_routing_keeps_group_count_fixed(self):
        from model_trace.graph.device_shapes import runner_shapes
        node = dict(op="npu.npu_moe_init_routing_v2.default",
                    inputs=[dict(tensor=dict(shape=s)) for s in ([6, 5120], [6, 6])],
                    output=[dict(shape=s) for s in ([36, 5120], [36], [6], [36])])
        rule = runner_shapes(node, 6, 6)
        self.assertEqual(rule["inputs"][1], ["B", 6])
        self.assertEqual(rule["outputs"], [["6B", 5120], ["6B"], [6], ["6B"]])

    def test_cache_capacity_is_not_batch(self):
        from model_trace.graph.device_shapes import runner_shapes
        node = dict(op="_C_ascend.npu_sparse_flash_mla.default",
                    inputs=[dict(tensor=dict(shape=s)) for s in
                            ([4, 64, 512], [4096, 128, 1, 512], [4, 4], [5], [64], [1024])],
                    output=None)
        self.assertEqual(runner_shapes(node, 4, 6)["inputs"],
                         [["B", 64, 512], [4096, 128, 1, 512], ["B", 4], ["B+1"], [64], [1024]])
