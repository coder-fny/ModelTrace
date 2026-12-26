import unittest

import torch
from torch import nn

from model_trace.view.chrome import dimension
from model_trace.graph.device_shapes import project, runner_shapes
from model_trace.engine.discovery import module_roles_by_type
from model_trace.recording.dispatch import DispatchRecorder
from model_trace.graph.modules import module_roles
from model_trace.parallel.runtime import Parallel


class ParallelTraceTest(unittest.TestCase):
    def test_moe_container_does_not_label_decoder(self):
        class ExampleMoeForCausalLM(nn.Module):
            pass

        class ExampleMoeDecoderLayer(nn.Module):
            pass

        class SparseMoeBlock(nn.Module):
            pass

        model = ExampleMoeForCausalLM()
        model.decoder = ExampleMoeDecoderLayer()
        model.decoder.input_layernorm = nn.LayerNorm(4)
        model.decoder.mlp = SparseMoeBlock()
        model.decoder.mlp.gate = nn.Linear(4, 2)
        roles = module_roles_by_type(model)
        self.assertNotIn("", roles)
        self.assertNotIn("decoder", roles)
        self.assertEqual(roles["decoder.input_layernorm"], "Norm")
        self.assertEqual(roles["decoder.mlp.gate"], "MoE")
        self.assertEqual(module_roles([dict(module="decoder.input_layernorm",
                                            op="aten.add.Tensor")], True)[0], "Norm")

    def test_stack(self):
        rec = DispatchRecorder(nn.Identity())
        rec.capture_stacks = True
        x = torch.ones(4)
        with rec:
            for _ in range(2):
                x = x + 1
        self.assertEqual(len(rec.stacks), 1)
        stack = next(iter(rec.stacks))
        self.assertIn("test_parallel_trace.py:", stack)
        self.assertIn("in test_stack", stack)
        self.assertNotIn(__file__, stack)
        self.assertEqual([n["python_stack_id"] for n in rec.graph_nodes if "python_stack_id" in n], [0, 0])

    def test_stack_paths(self):
        from model_trace.recording.dispatch import _stack_file
        name = "package/attention/mla_v1.py"
        self.assertEqual(_stack_file("checkout/" + name, "package.attention"), name)
        self.assertEqual(_stack_file("env/site-packages/" + name, None), name)
        self.assertEqual(_stack_file("checkout/" + name, None), "mla_v1.py")

    def test_partition(self):
        for invalid in (dict(cp=2), dict(tp=4, cp=2, tp_rank=1, cp_rank=0)):
            with self.assertRaises(ValueError):
                Parallel(**invalid)
        self.assertNotIn("local_context", Parallel(tp=2, cp=2).scenario(4, 1024))
        with self.assertRaises(ValueError):
            Parallel(pp=2, pp_rank=2)
        with self.assertRaises(ValueError):
            Parallel(sp=2, tp=2).scenario(3, 8)
        load = Parallel(sp=2, tp=2, ep=64, dp=32).scenario(4, 129)
        self.assertEqual(load["shard_tokens"], 2)

    def test_exchange(self):
        from model_trace.parallel.virtual import VirtualGroup
        send = torch.arange(12).reshape(2, 6)
        for rank in range(2):
            output = torch.empty_like(send)
            VirtualGroup(2, rank).exchange_into(output, send)
            self.assertTrue(torch.equal(output, send[rank].expand_as(output)))

    def test_shard(self):
        node = dict(op="npu.npu_moe_init_routing_v2.default", module="layers.2.mlp.experts",
                    inputs=[dict(tensor=dict(shape=s)) for s in ([2, 2048], [2, 8])],
                    output=[dict(shape=s) for s in ([16, 2048], [16], [4], [16])])
        rule = runner_shapes(node, 4, 8, sp=2)
        self.assertEqual(dimension(rule["inputs"][0][0]), "bs/2")
        self.assertEqual(project(rule["outputs"], 6), [[24, 2048], [24], [4], [24]])
        with self.assertRaises(ValueError):
            project(rule["inputs"], 3)
