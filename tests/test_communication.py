import unittest

import torch

from model_trace.view.chrome import profile
from model_trace.parallel.communication import MC2Transport, annotate


class CommunicationTest(unittest.TestCase):
    def test_rank_and_collective_from_dispatch_call(self):
        run = dict(dp=64, rank=3, tp=1, tp_rank=0, ep=64, ep_rank=3)
        node = dict(op="vllm.reduce_scatter.default", call=dict(args=[{"edge": 0}, 0, 64, "model_trace_dp"]))
        annotate(node, run)
        ctx = node["op_context"]
        self.assertEqual((ctx["group"], ctx["world_size"], ctx["rank"]), ("dp", 64, 3))
        self.assertEqual(ctx["collective"], "ReduceScatter")
        real = dict(op="aten.mul.Tensor", call=dict(args=[]))
        annotate(real, run)
        self.assertNotIn("op_context", real)

    def test_simulation_kernels_collapse_only_inside_one_dispatch(self):
        def task(idx, op, kernel, ctx=None):
            return dict(dispatch_id=idx, op=op, name=kernel, label=kernel, module="MoE",
                        layer="Layer 2", stream=1, inputs=[], rule=None, op_context=ctx)
        ctx = dict(collective="ReduceScatter", group="ep", source="simulated", world_size=64,
                   rank=3, assumption="symmetric_replicas")
        tasks = [task(i, "vllm.reduce_scatter.default", kernel, ctx)
                 for i in (0, 1) for kernel in ("Cast", "Muls", "Cast")]
        tasks.extend([task(2, "aten.mul.Tensor", "Muls"),
                      task(3, "npu.npu_clipped_swiglu.default", "ClippedSwiglu")])
        events = profile([dict(tasks=tasks, tokens=4)])["traceEvents"]
        ops = [e for e in events if e["tid"] == 3 and e["ph"] == "X"]
        self.assertEqual([e["ts"] for e in ops], list(range(4)))
        self.assertEqual([e["name"] for e in ops], ["EP ReduceScatter [sim]"]*2 + ["Muls", "ClippedSwiGLU"])
        self.assertEqual(ops[0]["args"]["simulation_kernels"], ["Cast", "Muls", "Cast"])
        self.assertNotIn("kernel", ops[0]["args"])
        self.assertEqual(ops[-1]["cat"], "NPU fusion")
        self.assertEqual(ops[-1]["args"]["kernel"], "ClippedSwiglu")

    def test_mc2_active_rows_and_local_return(self):
        t = MC2Transport(2, 1, False)
        ids = torch.tensor([[0, 2], [3, 1], [3, 2]])
        x = torch.tensor([[1., 2.], [3., 4.], [5., 6.]])
        bound = dict(x=x, expert_ids=ids, moe_expert_num=4, expert_token_nums_type=0,
                     x_active_mask=torch.tensor([True, True, False]))
        out = [torch.zeros(12, 2), None, torch.zeros(1), torch.zeros(2, dtype=torch.long)]
        t.dispatch(bound, out)
        self.assertEqual(out[3].tolist(), [2, 4])
        self.assertEqual(out[0][:4].tolist(), [x[0].tolist()]*2 + [x[1].tolist()]*2)
        result = t.combine(dict(expand_x=out[0], assist_info_for_combine=out[2],
                                expert_scales=torch.ones_like(ids).float()), x)
        self.assertTrue(torch.equal(result, torch.tensor([[1., 2.], [3., 4.], [0., 0.]])))
        self.assertFalse(t.pending)
