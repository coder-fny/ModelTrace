"""Real dispatcher failures and CPU references, with no vLLM dependency."""
import json
import tempfile
import unittest
from pathlib import Path

import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx

from model_trace.adaptation import Adaptation, validate


@torch.library.custom_op("mt_test::activation", mutates_args=())
def activation(x: torch.Tensor) -> torch.Tensor:
    return torch.relu(x)


@torch.library.custom_op("mt_test::projection", mutates_args=())
def projection(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return torch.mm(x, w)


@torch.library.custom_op("mt_test::unknown", mutates_args=())
def unknown(x: torch.Tensor) -> torch.Tensor:
    return x[x > 0]


def capture():
    with FakeTensorMode(allow_fallback_kernels=False):
        x = torch.empty(16, 32)
        w = torch.empty(32, 8)
        return make_fx(lambda x, w: activation(projection(x, w)), tracing_mode="fake")(x, w)


class TestAdapt(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name)

    def test_retry_and_reuse(self):
        for rules in [None, self.out / "verified_rules.json"]:
            with Adaptation(self.out, rules=rules) as session:
                graph = session.execute(capture)
                self.assertEqual(len(session.history), 2)
                self.assertTrue(all(e["cached"] == bool(rules) for e in session.history))
                self.assertEqual(list(graph.graph.nodes)[-2].meta["val"].shape, (16, 8))
                self.assertTrue(all(e["status"] == "forward_passed" for e in session.history))
            self.assertIsNone(activation._abstract_fn)
            self.assertIsNone(projection._abstract_fn)

    def test_reject_incorrect_shape(self):
        with self.assertRaisesRegex(ValueError, "metadata mismatch"):
            validate(projection._opoverload, lambda x, w: x, "mm", torch.float32)

    def test_stale_rule(self):
        rules = self.out / "old.json"
        rules.write_text(json.dumps({"mt_test.projection.default": {"recipe": "clone"}}))
        with Adaptation(self.out, rules=rules) as session, self.assertRaises(RuntimeError):
            session.execute(capture)
        self.assertIn("Cached rule differs", session.history[0]["reason"])
        self.assertIsNone(projection._abstract_fn)

    def test_dtype_guard(self):
        from model_trace.fake_runtime import fake_conversion_guard
        original = torch.nn.Module.to
        with FakeTensorMode(allow_fallback_kernels=False), fake_conversion_guard():
            model = torch.nn.Linear(8, 4)
            model.tied = model.weight
            model.register_buffer("ids", torch.arange(3))
            model.to(dtype=torch.bfloat16)
            self.assertIs(model.tied, model.weight)
            self.assertEqual(model.weight.dtype, torch.bfloat16)
            self.assertEqual(model.ids.dtype, torch.int64)
        self.assertIs(original, torch.nn.Module.to)

    def test_missing_library_kernel(self):
        lib = torch.library.Library("no_meta_example", "DEF")
        self.addCleanup(lib._destroy)
        lib.define("unknown(Tensor x) -> Tensor")
        lib.impl("unknown", torch.relu, "CPU")
        with Adaptation(self.out) as session, self.assertRaises(RuntimeError):
            with FakeTensorMode(allow_fallback_kernels=False):
                session.execute(lambda: torch.ops.no_meta_example.unknown(torch.empty(3)))
        self.assertEqual(session.history[0]["inputs"][0]["shape"], [3])
        self.assertEqual(session.history[0]["status"], "blocked")

    def test_reject_unknown(self):
        with Adaptation(self.out) as session, self.assertRaises(RuntimeError):
            with FakeTensorMode(allow_fallback_kernels=False):
                session.execute(lambda: unknown(torch.empty(3)))
        self.assertEqual(session.history[0]["status"], "blocked")
        self.assertIsNone(unknown._abstract_fn)

    def test_limit(self):
        with Adaptation(self.out, limit=1) as session, self.assertRaises(RuntimeError):
            session.execute(capture)
        self.assertIn("limit", session.history[-1]["reason"])
        self.assertIsNone(projection._abstract_fn)
        self.assertFalse((self.out / "verified_rules.json").exists())


if __name__ == "__main__":
    unittest.main()
