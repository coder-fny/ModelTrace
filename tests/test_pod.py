import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch

from model_trace.parallel.pod import engram_buffer, provider, transport
from model_trace.engine.serve import single_device


class TestPod(unittest.TestCase):
    def test_single_device(self):
        config = dict(enable_deepgemm_pod_w4a4=True)
        engine = NS(additional_config=config, load_format="auto", data_parallel_size=8,
                    data_parallel_size_local=8, max_model_len=8192, max_num_seqs=16,
                    max_num_batched_tokens=8192)
        args = NS(phase="prefill", model=Path("."), context=0, query_len=128,
                  parallel=NS(tp=1, dp=8, ep=8, rank=0), engine=engine,
                  scheduled=512, tokens=4, scenario={})
        single_device(engine, args)
        self.assertEqual(engine.load_format, "dummy")
        self.assertEqual(engine.data_parallel_size, 8)
        self.assertTrue(engine.additional_config["enable_deepgemm_pod_w4a4"])
        args.phase = "decode"
        with self.assertRaises(ValueError):
            single_device(engine, args)
        with self.assertRaises(ValueError), transport(engine, args):
            self.fail()

    def test_implementation_relative_buffer(self):
        from model_trace.cpu import registrations
        model = NS(__module__=registrations.__name__)
        self.assertIsNone(engram_buffer(model))
        with patch.dict(sys.modules, {"model_trace.cpu.engram.edp_buffer": NS(EngramEpdBuffer=object)}):
            self.assertIs(engram_buffer(model), object)

    def test_local_provider(self):
        pod = MagicMock()
        pod.SymmBuffer.return_value.num_experts = 48
        pod.SymmBuffer.return_value.mma_type = "fp4xfp4"
        stats = {"calls": 0}
        with patch.dict(sys.modules, {"deep_gemm_pod": pod, "torch": NS(int8="packed")}):
            api = provider(stats, 8, 384, 6, 8192, None, low_latency=False)
            with self.assertRaises(ValueError):
                api.SymmBuffer(NS(size=lambda: 8), 384, input_dtype="packed")
            group = NS(size=lambda: 1)
            buf = api.SymmBuffer(group, 384, input_dtype="packed")
            pod.SymmBuffer.assert_called_once_with(group, 48, input_dtype="packed")
            api.fp8_fp4_mega_moe(NS(size=lambda axis: 0), None, None, buf)
            self.assertEqual(stats["calls"], 0)
            out = NS(size=lambda axis: 512)
            api.fp8_fp4_mega_moe(out, "l1", "l2", buf, low_latency=False)
            self.assertEqual(stats["calls"], 1)
            buf.topk_idx.__getitem__.assert_called_once_with(slice(None, 512))
            buf.topk_idx.__getitem__.return_value.remainder_.assert_called_once_with(48)
            pod.fp8_fp4_mega_moe.assert_called_with(out, "l1", "l2", buf, low_latency=False)
            pod.SymmBuffer.return_value.mma_type = "fp8xfp4"
            with self.assertRaises(RuntimeError):
                api.SymmBuffer(group, 384, input_dtype="packed")

    def test_direct_kernel_launch(self):
        from model_trace.graph.correlation import summarize
        for name in ("Node@launch", "AscendCL@aclrtLaunchKernelWithHostArgs"):
            events = [
                dict(ph="X", pid=1, tid=1, ts=1, dur=5, name="MT/0/test"),
                dict(ph="X", pid=2, tid=1, ts=2, dur=1, name=name, args={"connection_id": 10}),
                dict(ph="X", pid=3, tid=4, ts=8, dur=1, name="vendor",
                     args={"Task Type": "MIX_AIC", "connection_id": 10}),
            ]
            data = dict(nodes=[dict(id=0, op="test")])
            self.assertEqual(summarize(data, events)["tasks"][0]["parent"], 0)
            events.append(dict(events[1], ts=3))
            self.assertIsNone(summarize(data, events)["tasks"][0]["parent"])
