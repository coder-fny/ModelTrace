import unittest
import torch

from model_trace.chrome import profile
from model_trace.device_shapes import device_case
from model_trace.runtime import Parallel, Pages


class RuntimeTests(unittest.TestCase):
    def test_parallel(self):
        for ep in (32, 64):
            s = Parallel(dp=64, ep=ep, rank=35).scenario(4, 129, 256, 8)
            self.assertEqual(s["global_batch"], 256)
            self.assertEqual(s["ep_rank"], 35 % ep)
            self.assertEqual(s["route"]["expert_tokens"], [ep//8]*(256//ep))
        for kw in (dict(tp=2), dict(dp=3, ep=2), dict(rank=-1)):
            with self.assertRaises(ValueError):
                Parallel(**kw)

    def test_pages(self):
        for length in (1, 64, 128, 129, 513):
            pages = Pages(3, length)
            table, slots = pages.mapping("cpu")
            x = pages.allocate(2, 8, device="cpu", dtype=torch.float32)
            self.assertEqual(table.numel(), x.shape[0])
            x[slots[:,0], slots[:,1]] = 1
            self.assertTrue(pages.active(x).eq(1).all())
            self.assertEqual(int(x.sum()), 48)

    def test_chrome(self):
        node = dict(op="npu.npu_grouped_matmul.default",
                    inputs=[dict(tensor=dict(shape=s)) for s in [[32,256],[4,256,128],[4]]],
                    output=[dict(shape=[32,128])])
        tasks = [dict(ts=ts, dur=3.25, stream=stream, kind="KERNEL", name="GMM",
                      parent=0, launch=None, inputs=[]) for ts,stream in [(5,2),(6,3)]]
        case = device_case(dict(nodes=[node], tasks=tasks, tokens=4, topk=8))
        a,b = [t for t in profile([case])["traceEvents"] if t.get("cat")=="NPU"]
        self.assertEqual((a["ts"], b["ts"], b["dur"]), (0,1,1))
        self.assertEqual(a["tid"], b["tid"])
        self.assertEqual(a["name"], "GMM")
        self.assertNotEqual(a["args"]["stream"], b["args"]["stream"])
        self.assertEqual(a["args"]["inputs"], "[8*bs, 256] [4, 256, 128] [4]")
        self.assertEqual(a["args"]["outputs_actual"], "[32, 128]")

        case["tasks"] = [dict(a_task, layer=f"Layer {i}") for i, a_task in
                         zip((0, 0, 1, 0), case["tasks"] * 2)]
        events = profile([case])["traceEvents"]
        spans = [t for t in events if t.get("cat") == "Layer"]
        ops = [t for t in events if t.get("cat") == "NPU"]
        self.assertEqual([(t["name"], t["ts"], t["dur"]) for t in spans],
                         [("Layer 0", 0, 2), ("Layer 1", 2, 1), ("Layer 0", 3, 1)])
        self.assertEqual([(t["tid"], t["ts"], t["dur"]) for t in ops],
                         [(3, i, 1) for i in range(4)])
        self.assertEqual({t["tid"] for t in spans}, {1})

        modules = [t for t in events if t.get("cat") == "Module"]
        self.assertEqual([(t["tid"], t["ts"], t["dur"]) for t in modules],
                         [(2, 0, 2), (2, 2, 1), (2, 3, 1)])

    def test_cache_module(self):
        from model_trace.modules import module_roles
        def node(op, *sources, path=""):
            return dict(op=op, module="self_attn"+path, inputs=[dict(source=i) for i in sources])
        write = "_C_ascend.npu_scatter_nd_update_sk.default"
        roles = module_roles([node("aten.matmul.default", path=".indexer.wk"),
                              node("aten.view.default", 0), node(write, None, None, 1),
                              node("flash_trace.pool.default"), node(write, None, None, 3),
                              node(write, None, None, None)])
        self.assertEqual([roles[i] for i in (2,4,5)], ["Indexer", "Compressor", "Attention"])
