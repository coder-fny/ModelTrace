"""Bounded, source-backed FakeTensor adaptation. No execution of generated code."""
import ast
import hashlib
import inspect
import json
import textwrap
import traceback
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
from torch._library.custom_ops import CustomOpDef
from torch._subclasses.fake_tensor import FakeTensorMode, unset_fake_temporarily

# Reviewed decompositions. Require exact source, tensor-only arguments and a
# single fresh result. A schema by itself does not establish an output shape.
RECIPES = {name: getattr(torch, name) for name in
           ("relu", "sigmoid", "tanh", "sin", "cos", "neg", "abs", "clone",
            "add", "sub", "mul", "mm", "matmul")}


def metadata(t):
    return dict(shape=list(t.shape), dtype=str(t.dtype), stride=list(t.stride()),
                device=str(t.device), layout=str(t.layout), offset=t.storage_offset())


def locate(exc):
    """Recover dispatcher information even when make_fx wraps the exception."""
    seen = set()
    while exc and id(exc) not in seen:
        seen.add(id(exc))
        for frame, _ in reversed(list(traceback.walk_tb(exc.__traceback__))):
            local = frame.f_locals
            obj = local.get("self")
            if isinstance(obj, CustomOpDef) and obj._abstract_fn is None and frame.f_code.co_name == "fake_impl":
                return obj._opoverload, obj, local.get("args", ()), local.get("kwargs", {})
            func = getattr(exc, "func", None)
            if isinstance(func, torch._ops.OpOverload) and local.get("func") is func:
                return func, None, local.get("args", ()), local.get("kwargs", {})
        exc = exc.__cause__ or exc.__context__
    return None


def describe(failure):
    op, definition, args, kwargs = failure
    def value(x):
        return metadata(x) if isinstance(x, torch.Tensor) else type(x).__name__
    result = dict(operator=str(op), schema=str(op._schema), inputs=[value(x) for x in args],
                  kwargs={k: value(v) for k, v in kwargs.items()})
    if definition is not None:
        fn = definition._init_fn
        try:
            source = textwrap.dedent(inspect.getsource(fn))
            result.update(source=inspect.getsourcefile(fn), line=inspect.getsourcelines(fn)[1],
                          source_hash=hashlib.sha256(source.encode()).hexdigest())
        except (OSError, TypeError):
            pass
    return result


def propose(definition, info):
    if definition is None or "source_hash" not in info:
        raise ValueError("No inspectable Python custom op implementation")
    schema = definition._opoverload._schema
    if (len(schema.returns) != 1 or len(schema.arguments) not in (1, 2)
            or any(str(a.type) != "Tensor" or a.alias_info is not None
                   for a in [*schema.arguments, *schema.returns])):
        raise ValueError("Requires functional Tensor arguments and one fresh Tensor result")
    fn = definition._init_fn
    body = ast.parse(textwrap.dedent(inspect.getsource(fn))).body[0].body
    if len(body) != 1 or not isinstance(body[0], ast.Return):
        raise ValueError("No reviewed single-expression decomposition")
    call = body[0].value
    if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
            and isinstance(call.func.value, ast.Name) and call.func.value.id == "torch"
            and fn.__globals__.get("torch") is torch and call.func.attr in RECIPES
            and not call.keywords and all(isinstance(a, ast.Name) for a in call.args)
            and [a.id for a in call.args] == [a.name for a in schema.arguments]):
        raise ValueError("Unsupported expression, request source review")
    return call.func.attr


def validate(op, candidate, recipe, dtype):
    """Use bounded real CPU tensors, then replay identical cases in fake mode."""
    if dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError("Unsupported probe dtype")
    results = []
    with unset_fake_temporarily(), torch.no_grad(), torch.device("cpu"):
        for n, width in [(1, 1), (3, 7), (0, 4), (8, 16)]:
            x = torch.ones(width, n, dtype=dtype).t()
            args = [x]
            if len(op._schema.arguments) == 2:
                shape = (width, 5) if recipe in ("mm", "matmul") else (1, width)
                args.append(torch.ones(shape, dtype=dtype))
            actual = op(*args)
            if not isinstance(actual, torch.Tensor) or any(torch._C._is_alias_of(actual, t) for t in args):
                raise ValueError("Unexpected output or alias")
            with FakeTensorMode(allow_fallback_kernels=False) as mode:
                fake = candidate(*(mode.from_tensor(t) for t in args))
                if not isinstance(fake, torch.Tensor) or metadata(fake) != metadata(actual):
                    raise ValueError("Candidate metadata mismatch")
            results.append(metadata(actual))
    return results


class Adaptation(ExitStack):
    """Keep registrations local to a single offline tracing session."""
    def __init__(self, output, limit=4, rules=None):
        super().__init__()
        self.output = Path(output)
        self.limit = limit
        self.verified = {}
        self.history = []
        self.rules = json.loads(Path(rules).read_text(encoding="utf8")) if rules else {}
        if not isinstance(self.rules, dict):
            raise ValueError("Expected an operator-to-rule JSON object")

    def save(self, name, obj):
        (self.output / name).write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf8")

    def execute(self, forward):
        while True:
            try:
                graph = forward()
            except Exception as error:
                failure = locate(error)
                if failure is None:
                    raise
                info = describe(failure)
                entry = dict(info, status="blocked")
                self.history.append(entry)
                try:
                    self.install(failure, info, entry)
                except Exception as rejected:
                    entry["reason"] = str(rejected)
                    self.save("adaptation.json", self.history)
                    raise error from rejected
                self.save("adaptation.json", self.history)
                continue
            for e in self.history:
                if e["status"] == "registered":
                    e["status"] = "forward_passed"
            self.save("adaptation.json", self.history)
            self.save("verified_rules.json", self.verified)
            return graph

    def install(self, failure, info, entry):
        op, definition, args, kwargs = failure
        key = str(op)
        if key in self.verified or len(self.verified) >= self.limit:
            raise ValueError("Repeated failure or adaptation limit reached")
        cached = self.rules.get(key)
        recipe = propose(definition, info)
        if kwargs or len(args) != len(op._schema.arguments) or any(
                not isinstance(t, torch.Tensor) or t.device.type != "cpu" or
                t.dtype != args[0].dtype or t.layout != torch.strided for t in args):
            raise ValueError("Unsupported input contract")
        rule = dict(schema=info["schema"], source_hash=info["source_hash"],
                    recipe=recipe, torch=str(torch.__version__))
        if key in self.rules and cached != rule:
            raise ValueError("Cached rule differs from installed source or schema")
        entry.update(candidate=rule, cached=key in self.rules)
        kernel = RECIPES[cached["recipe"] if cached else recipe]

        def candidate(*inputs):
            return kernel(*inputs)

        entry["cpu_checks"] = validate(op, candidate, recipe, args[0].dtype)
        self.enter_context(patch.object(definition, "_abstract_fn", None))
        definition.register_fake(candidate)
        self.verified[key] = rule
        entry["status"] = "registered"
