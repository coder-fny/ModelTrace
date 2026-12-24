from contextlib import contextmanager
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from model_trace.engine.runner import observe_registrations, _active_recorder


class CompositeTest(unittest.TestCase):
    def test_registration_and_one_execution(self):
        args = SimpleNamespace()
        callbacks = {}
        calls = []

        def register(lib, name, impl, **kw):
            callbacks[name] = impl

        def fn(x):
            calls.append(x)
            return x + 1

        @contextmanager
        def marker():
            calls.append("enter")
            yield
            calls.append("leave")

        lib = SimpleNamespace(ns="vllm")
        with patch.object(torch.library.Library, "impl", register), observe_registrations(args):
            for name in ("unknown_composite", "all_gather"):
                torch.library.Library.impl(lib, name, fn, dispatch_key="PrivateUse1")
            torch.library.Library.impl(lib, "fake", fn, dispatch_key="Meta")
        self.assertEqual(args.delegates, {"vllm.unknown_composite.default"})
        self.assertIs(callbacks["all_gather"], fn)
        self.assertIs(callbacks["fake"], fn)
        self.assertEqual(callbacks["unknown_composite"](5), 6)
        token = _active_recorder.set(marker())
        try:
            self.assertEqual(callbacks["unknown_composite"](7), 8)
        finally:
            _active_recorder.reset(token)
        self.assertEqual(calls, [5, "enter", 7, "leave"])
