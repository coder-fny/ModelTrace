import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from model_trace.native import main
from model_trace.engine.serve import split_command


def engine(model):
    return SimpleNamespace(model=str(model), tensor_parallel_size=2, data_parallel_size=32,
        enable_expert_parallel=True, data_parallel_rank=None, data_parallel_start_rank=2,
        pipeline_parallel_size=1, decode_context_parallel_size=2, dtype="bfloat16",
        additional_config={"enable_force_eplb": True, "custom": 123},
        max_model_len=4096, max_num_seqs=64, max_num_batched_tokens=4096,
        load_format="auto", enforce_eager=False, enable_prefix_caching=True)


class TestServe(unittest.TestCase):
    def test_command(self):
        cmd = Path("examples/dsv41-ep64.serve").read_text()
        argv = split_command(cmd)
        self.assertEqual(argv[:2], ["serve", "examples/demo-dsv41"])
        self.assertEqual(json.loads(argv[-1]), {"enable_force_eplb": True})
        self.assertEqual(split_command("vllm serve 'path with space' -tp 2 # note")[1], "path with space")
        for bad in ("echo run", "vllm serve $MODEL_PATH", "vllm serve x; exit",
                    "vllm serve x | cat", "vllm serve $(pwd)", "vllm serve x >log"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                split_command(bad)

    def invoke(self, opts, **settings):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.json").write_text('{"num_local_experts":384}')
            parsed = engine(root)
            vars(parsed).update(settings)
            command = "vllm serve " + tmp
            source = root / "launch.txt"
            source.write_text(command)
            argv = ["native", "--output", str(root / "view"), *opts]
            argv.extend(["--serve-file", str(source)] if "--phase" in opts else ["--serve-command", command])

            def run(args):
                args.output.mkdir()
                (args.output / "execution_graph.json").write_text("{}")
                (args.output / "trace_view.json").write_text("{}")

            with patch("sys.argv", argv), patch("model_trace.engine.serve.parse_engine", return_value=parsed) as parser, \
                    patch("model_trace.engine.runner.run", side_effect=run) as worker:
                main()
            parser.assert_called_once_with(command)
            args = worker.call_args.args[0]
            self.assertIs(args.engine, parsed)
            self.assertEqual(parsed.data_parallel_size, 1)
            self.assertEqual(parsed.load_format, "dummy")
            self.assertEqual(parsed.model, str(root.resolve()))
            self.assertNotIn(str(root.resolve()), json.dumps(args.scenario))
            self.assertFalse(parsed.enforce_eager)
            self.assertTrue(parsed.enable_prefix_caching)
            self.assertEqual(parsed.additional_config["custom"], 123)
            self.assertEqual(parsed.max_num_seqs, 64)
            return args.scenario

    def test_file_prefill(self):
        run = self.invoke(["--rank", "3", "--tp-rank", "1", "--phase", "prefill", "--prompt-len", "32"])
        self.assertEqual((run["dp"], run["ep"], run["ep_rank"], run["cp_rank"]), (32, 64, 7, 1))
        self.assertEqual(run["scheduled_tokens"], 128)
        self.assertTrue(run["enable_force_eplb"])

    def test_inline_decode(self):
        run = self.invoke(["--context", "129"])
        self.assertEqual((run["phase"], run["rank"], run["tokens"]), ("decode", 2, 4))

    def test_unsupported_or_oversized(self):
        for settings in (dict(max_num_seqs=1), dict(max_model_len=32), dict(max_num_batched_tokens=3),
                         dict(kv_transfer_config={"kv_role": "kv_producer"}),
                         dict(additional_config={"enable_force_eplb": "false"})):
            with self.subTest(settings=settings), patch("sys.stderr"), self.assertRaises(SystemExit):
                self.invoke([], **settings)
