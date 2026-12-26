"""Record eager dispatcher calls and snapshot views before each kernel runs."""
from contextlib import ExitStack, contextmanager
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

from model_trace.graph.execution import (Identities, declaration, encode, return_tree,
                                   storage_of, unknown)


def _stack_file(filename, package):
    """Retain installed package paths without exposing local directory prefixes."""
    path = filename.replace("\\", "/")
    for marker in ("/site-packages/", "/dist-packages/"):
        if marker in path:
            return path.rsplit(marker, 1)[1]
    # Editable installs also need package-relative paths for module attribution.
    name = path.rsplit("/", 1)[-1]
    if package:
        relative = f"{package.replace('.', '/')}/{name}"
        if path == relative or path.endswith("/" + relative):
            return relative
    return name


def tensors(value):
    return [t for t in tree_leaves(value) if isinstance(t, torch.Tensor)]


class DispatchRecorder(TorchDispatchMode):
    """One forward. Keep metadata without pinning transient device tensors."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.names = {id(p): name for name, p in model.named_parameters()}
        self.weights = {storage_of(p): name for name, p in model.named_parameters()
                        if storage_of(p) is not None}
        self.ids = Identities(weak=True)
        self.schemas = {}
        self.graph_nodes = []
        self.producer = {}
        self.storage_source = {}
        self.last_write = {}
        self.records = []
        self.layer = "Input"
        self.modules = []
        self.stacks = {}
        self.capture_stacks = False
        self._stack_ids = {}
        self._codes = {}
        self._parameters = {}

    def stack_id(self):
        """Intern Python frames without retaining frames, arguments or source text."""
        import sys
        frame = sys._getframe(2)
        frames = []
        while frame is not None:
            code = frame.f_code
            if code.co_name != "__torch_dispatch__":
                # Avoid repeatedly hashing whole code objects on deep model stacks.
                ref = id(code)
                if ref not in self._codes:
                    filename = _stack_file(code.co_filename, frame.f_globals.get("__package__"))
                    self._codes[ref] = (code, filename)
                frames.append((ref, frame.f_lineno))
            frame = frame.f_back
        key = tuple(frames)
        if key not in self._stack_ids:
            stack = "\n".join(
                f"{filename}:{line} in {c.co_name}"
                for ref, line in frames for c, filename in (self._codes[ref],))
            self._stack_ids[key] = self.stacks.setdefault(stack, len(self.stacks))
        return self._stack_ids[key]

    @contextmanager
    def layers(self, layers, *, scopes=False):
        indices = {layer: i for i, layer in enumerate(layers)}

        active = []

        def enter(module, path):
            # Python profiling scopes cannot become part of a Dynamo full graph.
            if torch.compiler.is_compiling():
                return
            self.modules.append(path)
            if module in indices:
                self.layer = f"Layer {indices[module]}"

            if scopes:
                frame = ExitStack()
                active.append(frame)
                if module in indices:
                    frame.enter_context(torch.profiler.record_function("MTLayer/" + self.layer))
                frame.enter_context(torch.profiler.record_function("MTModule/" + path))

        def leave(module, args, output):
            if torch.compiler.is_compiling():
                return
            if scopes:
                active.pop().close()
            self.modules.pop()
            if module in indices:
                self.layer = "Output"

        with ExitStack() as stack:
            for path, module in self.model.named_modules():
                stack.enter_context(module.register_forward_pre_hook(
                    lambda m, a, p=path or type(self.model).__name__: enter(m, p)))
                stack.enter_context(module.register_forward_hook(leave, always_call=True))
            yield

    def invoke(self, func, args, kwargs):
        return func(*args, **kwargs)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        # Profiler scopes carry opaque handles, not model data or device work.
        op = str(func)
        if op.startswith("profiler._record_function_"):
            return func(*args, **kwargs)
        index = len(self.records)
        name = f"op{index}"
        schema = getattr(func, "_schema", None)
        missing = []
        if schema is None:
            for key in ("schema_ref", "writes"):
                unknown(missing, "call."+key, "schema_unavailable")
        else:
            if op not in self.schemas:
                self.schemas[op] = declaration(op, schema)
            missing.extend(self.schemas[op]["missing"])

        inputs, deps, weights, writes = [], [], [], []
        legacy_inputs, legacy_writes, legacy_deps = [], [], []
        targets = []

        def argument(v, path, arg):
            def edge(t, location):
                i = len(inputs)
                meta = self.ids.metadata(t, missing, f"inputs[{i}].tensor")
                tid, sid = meta["tensor_id"], meta["storage_id"]
                param = self.names.get(id(t), self.weights.get(storage_of(t)))
                if tid not in self.producer:
                    self.producer[tid] = tid
                    self.graph_nodes.append(dict(id=tid, kind="get_attr" if param else "placeholder",
                        op=param or tid, inputs=[], weights=[], deps=[], output=meta,
                        origin="ascend_dispatch", missing=[]))
                source = self.producer[tid]
                inputs.append(dict(id=source, tensor=meta, device_type=t.device.type))
                if param and t.device.type == "npu" and not hasattr(t, "fake_mode"):
                    # A packed weight can have identical shape and stride to ND.
                    import torch_npu
                    inputs[-1]["npu_format"] = int(torch_npu.get_npu_format(t))
                if t.device.type == "cpu" and t.is_pinned():
                    inputs[-1]["pinned"] = True
                # Integer weight storage and scaled accumulator values are data.
                # Keep indices and routing inputs constrained even in the same call.
                role = getattr(arg, "name", None)
                if t.dtype == torch.int32 and param and role == "weight":
                    inputs[-1]["data_role"] = "integer_weight"
                elif (t.dtype == torch.int32 and role == "x" and source.startswith("op")
                      and {"weight_scale", "activation_scale"}.issubset(named)
                      and kwargs.get("weight_scale") is not None and kwargs.get("activation_scale") is not None):
                    inputs[-1]["data_role"] = "scaled_accumulator"
                elif getattr(self, "controls", None):
                    self.controls.observe(inputs[-1], t, arg, op, writer=self.last_write.get(sid))
                deps.append(source)
                if param:
                    weights.append(dict(name=param, operand=source, storage=meta))
                if sid in self.last_write:
                    deps.append(self.last_write[sid])
                if arg and arg.alias_info and arg.alias_info.is_write:
                    writes.append(dict(edge=i))
                    targets.append(sid)
                    legacy_writes.append(dict(argument=arg.name, tensor=meta))
                prev = source if source.startswith("op") else self.storage_source.get(sid)
                legacy_inputs.append(dict(tensor=meta, source=int(prev[2:]) if prev else None,
                                          weight=param))
                legacy_deps.extend(int(s[2:]) for s in (prev, self.last_write.get(sid)) if s and s.startswith("op"))
                return dict(edge=i)
            return encode(v, path, missing, edge)

        if op not in self._parameters:
            params = schema.arguments if schema else []
            self._parameters[op] = params, {p.name: p for p in params}
        params, named = self._parameters[op]
        positional = [argument(v, f"call.args[{i}]", params[i] if i < len(params) else None)
                      for i, v in enumerate(args)]
        keywords = {k: argument(v, "call.kwargs."+k, named.get(k)) for k, v in kwargs.items()}
        with torch.profiler.record_function(f"MT/{index}/{func}"):
            out = self.invoke(func, args, kwargs)
        if getattr(self, "controls", None) and schema is None:
            self.controls.invalidate()
        output = self.ids.metadata(out, missing)
        for sid in targets:
            if sid is not None:
                self.last_write[sid] = name
        for t in tensors(out):
            self.producer[self.ids.tensors[t]] = name
            storage = storage_of(t)
            sid = self.ids.storages.get(storage) if storage is not None else None
            if sid is not None:
                self.storage_source.setdefault(sid, name)
        call = dict(schema_ref=op if schema else None, args=positional, kwargs=keywords,
                    writes=writes, returns=return_tree(out, missing))
        row = dict(id=name, dispatch_id=index, op=op, kind="call_function", origin="ascend_dispatch",
                   inputs=inputs, weights=weights, deps=list(dict.fromkeys(deps)), output=output,
                   call=call, missing=missing)
        if self.modules:
            row["module"] = self.modules[-1]
        if self.layer.startswith("Layer "):
            row["layer"] = int(self.layer.split()[1])
        if self.capture_stacks:
            row["python_stack_id"] = self.stack_id()
        self.graph_nodes.append(row)
        self.records.append(dict(id=index, op=op, layer=self.layer, inputs=legacy_inputs,
                                 writes=legacy_writes, weights=[w["name"] for w in weights],
                                 deps=list(dict.fromkeys(legacy_deps)), output=output))
        return out

    def nodes(self):
        return self.records
