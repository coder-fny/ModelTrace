import unittest

from torch import nn

from model_trace.engine.discovery import discover_layers, module_roles_by_type
from model_trace.graph.symbols import propagate


class GenericTests(unittest.TestCase):
    def test_stack(self):
        model = nn.Module()
        model.vision = nn.ModuleList([nn.Identity(), nn.Identity()])
        model.decoder = nn.Module()
        model.decoder.h = nn.Sequential(nn.Identity(), nn.Identity())
        path, layers = discover_layers(model, 2)
        self.assertEqual(path, "decoder.h")
        self.assertEqual(list(layers), list(model.decoder.h))

    def test_ambiguous(self):
        model = nn.Module()
        model.x = nn.ModuleList([nn.Identity(), nn.Identity()])
        model.y = nn.ModuleList([nn.Identity(), nn.Identity()])
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            discover_layers(model, 2)

    def test_semantic_class(self):
        class CustomAttention(nn.Sequential):
            pass
        self.assertEqual(module_roles_by_type(CustomAttention(nn.Linear(3, 2)))["0"], "Attention")

    def test_dependencies(self):
        def tensor(name, *dims):
            return dict(tensor_id=name, shape=list(dims))
        def op(i, name, src, dst, args=()):
            return dict(id=i, op=f"aten.{name}.default", args=args,
                        inputs=[dict(tensor=src)], output=dst, layer="Layer 0")
        a = tensor("a", 4, 4, 8)
        b = tensor("b", 4, 4, 8)
        c = tensor("c", 4, 4, 8)
        d = tensor("d", 16, 8)
        nodes = [op(0, "custom", a, b), op(1, "transpose", b, c, [None, 0, 1]),
                 op(2, "reshape", b, d), op(3, "custom", tensor("fixed", 4, 8), None)]
        rules = propagate(nodes, 4, 1, {"a": 0})
        self.assertEqual(rules[0]["outputs"], [["B", 4, 8]])
        self.assertEqual(rules[1]["outputs"], [[4, "B", 8]])
        self.assertEqual(rules[2]["outputs"], [["4B", 8]])
        self.assertEqual(rules[3]["inputs"], [[4, 8]])
