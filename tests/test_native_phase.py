import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from model_trace.native import main
from model_trace.graph.symbols import propagate
from model_trace.graph.device_shapes import project


class TestNativePhase(unittest.TestCase):
    def test_native_cache_budget_includes_null_block_and_keeps_floor(self):
        from types import SimpleNamespace
        from model_trace.engine.runner import cache_budget
        cfg, groups = SimpleNamespace(cache_config=SimpleNamespace()), [object()]
        planning = SimpleNamespace()
        self.assertEqual(cache_budget(planning, cfg, groups), 2 << 30)
        planning.get_kv_cache_config_builder = lambda config: config
        planning._pool_bytes_per_block_from_builder = lambda builder, config, groups: 4096
        planning._max_memory_usage_bytes_from_groups = lambda builder, config, groups: 1 << 20
        self.assertEqual(cache_budget(planning, cfg, groups), 2 << 30)
        planning._max_memory_usage_bytes_from_groups = lambda builder, config, groups: 3 << 30
        self.assertEqual(cache_budget(planning, cfg, groups), (3 << 30) + 4096)
        self.assertEqual(cache_budget(planning, cfg, []), 2 << 30)
        cfg.cache_config.kv_cache_memory_bytes = 4 << 30
        self.assertEqual(cache_budget(planning, cfg, groups), 4 << 30)
        cfg.cache_config.kv_cache_memory_bytes = 0
        with self.assertRaisesRegex(ValueError, "positive"):
            cache_budget(planning, cfg, groups)

    def invoke(self, *options):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.json").write_text(json.dumps(dict(vocab_size=100, max_position_embeddings=512)))
            (root / "parallel.json").write_text('{"dcp":2,"tp":2,"tp_rank":1,"enable_force_eplb":true}')
            cmd = ["native", "--model", tmp, "--parallel", str(root/"parallel.json"),
                   "--output", str(root/"out"), "--batch-size", "3", *options]

            def run(args):
                args.output.mkdir()
                (args.output / "execution_graph.json").write_text('{"runs": []}')
                if args.capture_controls:
                    (args.output / "tensor_values.json").write_text('{"blobs": {}}')
                (args.output / "trace_streams.json").write_text('"single"')
                (args.output / "trace_view.json").write_text('"combined"')
                (args.output / "trace_compact.json").write_text('"compact"')

            with patch("sys.argv", cmd), patch("model_trace.engine.runner.run", side_effect=run) as worker:
                main()
            worker.assert_called_once()
            self.assertEqual({p.name for p in (root/"out").iterdir()}, {"trace_view.json", "execution_graph.json"})
            self.assertEqual(json.loads((root/"out/trace_view.json").read_text()),
                             "compact" if "--compact" in options else "single" if "--streams" in options else "combined")
            graph = json.loads((root / "out/execution_graph.json").read_text())
            self.assertEqual("tensor_values" in graph, "--capture-controls" in options)
            return worker.call_args.args[0].scenario

    def test_control_capture_is_bundled(self):
        self.invoke("--capture-controls")

    def test_compact_is_opt_in(self):
        self.invoke("--compact")
        self.invoke("--streams")

    def test_prefill(self):
        run = self.invoke("--phase", "prefill", "--prompt-len", "32")
        self.assertEqual((run["tokens"], run["scheduled_tokens"], run["context"]), (3, 96, 0))
        self.assertEqual(run["cp_rank"], 1)
        self.assertTrue(run["enable_force_eplb"])
        self.assertNotIn("route", run)

    def test_decode(self):
        run = self.invoke("--context", "31")
        self.assertEqual((run["phase"], run["scheduled_tokens"], run["query_len"]), ("decode", 3, 1))

    def test_disallow_mixed_request(self):
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            self.invoke("--phase", "prefill", "--context", "31")

    def test_prefill_sparse_metadata_keeps_request_units(self):
        node = dict(id=0, op="_C_ascend.npu_sparse_flash_mla.default", layer="Layer 2",
                    inputs=[dict(tensor=dict(shape=s)) for s in
                            ([512, 64, 512], [3969, 128, 1, 512], [4, 32], [5], [4], [64], [1024])],
                    kwargs={"ori_block_table": {"edge": 2}, "cu_seqlens_q": {"edge": 3},
                            "seqused_ori_kv": {"edge": 4}}, output=None)
        shapes = propagate([node], 4, 6, query_len=128)[0]["inputs"]
        self.assertEqual(shapes, [["128B", 64, 512], [3969, 128, 1, 512],
                                  ["B", 32], ["B+1"], ["B"], [64], [1024]])

    def test_token_projection(self):
        node = dict(id=0, op="aten.mm.default", layer="Layer 0",
                    inputs=[dict(tensor=dict(shape=s)) for s in ([128, 128], [128, 32])],
                    output=dict(shape=[128, 32]))
        shapes = propagate([node], 4, 1, query_len=32)[0]["inputs"]
        self.assertEqual(shapes, [["32B", 128], [128, 32]])
        self.assertEqual(project(shapes, 3), [[96, 128], [128, 32]])
