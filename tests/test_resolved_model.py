from types import SimpleNamespace
import unittest

from model_trace.engine.runner import resolved_model
from model_trace.parallel.runtime import Parallel


class ResolvedModelTest(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(tokens=4, context=129, query_len=1,
                                    parallel=Parallel(dp=8, ep=8, rank=3))
        self.model = SimpleNamespace(
            is_moe=True, get_vocab_size=lambda: 32000, max_model_len=130,
            get_num_experts=lambda: 8, get_num_experts_per_tok=lambda: 2,
            get_total_num_hidden_layers=lambda: 32,
            model_arch_config=SimpleNamespace(hidden_size=4096, total_num_attention_heads=32,
                                              total_num_kv_heads=8, head_size=128))

    def test_native_ep_uses_engine_metadata(self):
        scenario = self.args.parallel.scenario(4, 129, native=True)
        self.assertEqual(scenario["ep_rank"], 3)
        cfg = resolved_model(self.args, self.model)
        self.assertEqual((cfg.num_experts, cfg.num_experts_per_tok, cfg.num_hidden_layers), (8, 2, 32))
        self.assertEqual((cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim), (32, 8, 128))
        with self.assertRaises(ValueError):
            self.args.parallel.scenario(4, 129)

    def test_effective_limits(self):
        self.model.max_model_len = 129
        with self.assertRaisesRegex(ValueError, "max_model_len"):
            resolved_model(self.args, self.model)
        self.args.context = 0
        self.args.query_len = 128
        self.model.get_vocab_size = lambda: 3
        with self.assertRaisesRegex(ValueError, "vocabulary"):
            resolved_model(self.args, self.model)

    def test_dense_ep_is_rejected_after_resolution(self):
        self.model.is_moe = False
        with self.assertRaisesRegex(ValueError, "MoE"):
            resolved_model(self.args, self.model)
