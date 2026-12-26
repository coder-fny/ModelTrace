"""Run one physical vLLM Ascend worker with a logical expert group."""
import json
import tempfile
from time import perf_counter
from pathlib import Path
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from unittest.mock import patch

from model_trace.engine.scheduler import schedule_batch

_active_recorder = ContextVar("active_recorder", default=None)


@contextmanager
def observe_registrations(args):
    args.times = {}
    args.last = perf_counter()
    args.delegates = set()
    if getattr(args, "audit", None) == "off":
        yield
        return
    # Observe registrations before importing the platform plugin. Use the
    # registered eager callable for composite forwards, never a copied model.
    from torch.library import Library
    original = Library.impl

    def register(lib, op_name, fn, *a, **kw):
        key = kw.get("dispatch_key", a[0] if a else "")
        from model_trace.parallel.communication import COLLECTIVES
        name = str(op_name).removeprefix(lib.ns + "::")
        op = f"{lib.ns}.{name}" + ("" if "." in name else ".default")
        if (lib.ns in ("vllm", "vllm_ascend") and (key or lib.dispatch_key) == "PrivateUse1"
                and op not in COLLECTIVES and callable(fn)):
            args.delegates.add(op)
            implementation = fn

            @wraps(implementation)
            def observe(*inputs, **kwargs):
                recorder = _active_recorder.get()
                if recorder is None:
                    return implementation(*inputs, **kwargs)
                with recorder:
                    return implementation(*inputs, **kwargs)

            fn = observe
        return original(lib, op_name, fn, *a, **kw)

    with patch.object(Library, "impl", register):
        yield


def checkpoint(args, phase):
    now = perf_counter()
    args.times[phase] = round(now - args.last, 3)
    args.last = now


def resolved_model(args, model_config):
    """Validate against the effective vLLM config and project it onto the graph schema."""
    if args.tokens > model_config.get_vocab_size():
        raise ValueError("Synthetic request IDs exceed the vLLM vocabulary")
    if args.context + args.query_len > model_config.max_model_len:
        raise ValueError("Request exceeds vLLM max_model_len")
    if (args.parallel.ep > 1 or args.parallel.sp > 1) and not model_config.is_moe:
        raise ValueError("Native EP/SP requires a model recognized as MoE by vLLM")
    return model_dimensions(model_config)


def model_dimensions(model_config):
    """Use vLLM’s normalized text architecture for CPU and device captures."""
    from types import SimpleNamespace

    arch = model_config.model_arch_config
    return SimpleNamespace(
        hidden_size=arch.hidden_size, num_attention_heads=arch.total_num_attention_heads,
        num_key_value_heads=arch.total_num_kv_heads, head_dim=arch.head_size,
        num_hidden_layers=model_config.get_total_num_hidden_layers(),
        num_experts=model_config.get_num_experts(),
        num_experts_per_tok=model_config.get_num_experts_per_tok())


def cache_budget(planning, cfg, groups):
    """Size this single worker's cache for at least one full-length request."""
    requested = getattr(cfg.cache_config, "kv_cache_memory_bytes", None)
    if requested is not None:
        if requested <= 0:
            raise ValueError("kv_cache_memory_bytes must be positive")
        return requested  # The native planner validates explicit limits.
    floor = 2 << 30
    # Older planners do not expose the group-based sizing helpers.
    usage = getattr(planning, "_max_memory_usage_bytes_from_groups", None)
    block = getattr(planning, "_pool_bytes_per_block_from_builder", None)
    builder_for = getattr(planning, "get_kv_cache_config_builder", None)
    if not groups or usage is None or block is None or builder_for is None:
        return floor
    builder = builder_for(cfg)
    # Match vLLM's capacity check, including BlockPool's reserved null block.
    return max(floor, usage(builder, cfg, groups) + block(builder, cfg, groups))


def run(args):
    from model_trace.engine.serve import engine_from_directory
    from vllm.config import set_current_vllm_config
    from vllm_ascend.worker.worker import NPUWorker
    from vllm.v1.core import kv_cache_planning as planning
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        engine = args.engine or engine_from_directory(args)
        cfg = engine.create_engine_config()
        if (cfg.additional_config or {}).get("enable_deepgemm_pod_w4a4"):
            # Construct only one physical worker, then install virtual groups.
            cfg.parallel_config.data_parallel_size = 1
            cfg.parallel_config.data_parallel_size_local = 1
            cfg.parallel_config.data_parallel_rank = 0
        args.resolved_model = resolved_model(args, cfg.model_config)
        from contextlib import nullcontext
        from model_trace.recording.relocation import track
        with set_current_vllm_config(cfg), (nullcontext() if args.audit == "off" else track()) as allocations:
            args.allocations = allocations
            worker = NPUWorker(vllm_config=cfg, local_rank=0, rank=0,
                distributed_init_method=(path/"store").as_uri(), is_driver_worker=True)
            from model_trace.parallel.virtual import initialize_worker
            from model_trace.parallel.pod import transport
            with initialize_worker(worker, cfg, args.parallel) as exchanges, transport(cfg,args):
                checkpoint(args, "imports_and_worker")
                worker.load_model()
                if args.enable_force_eplb:
                    from vllm_ascend.ascend_config import get_ascend_config
                    if not get_ascend_config().enable_force_eplb:
                        raise RuntimeError("Ascend did not accept enable_force_eplb")
                from vllm.platforms import current_platform
                current_platform.update_block_size_for_backend(cfg)
                checkpoint(args, "load_model")
                specs = [worker.get_kv_cache_spec()]
                from vllm.v1.attention.backends.utils import resolve_kv_cache_layout
                layout = resolve_kv_cache_layout(cfg, [worker.get_supported_kv_cache_layouts()], specs[0].values())
                groups = planning.get_global_kv_cache_groups(cfg, specs)
                cfg.adjust_dcp_kv_cache_interleave_size(groups)
                worker.set_kv_cache_layout(layout.name, cfg.parallel_config.cp_kv_cache_interleave_size)
                budget = cache_budget(planning, cfg, groups)
                args.scenario["kv_cache_budget_bytes"] = budget
                print("KV cache budget (bytes)", budget, flush=True)
                cache, = planning.get_kv_cache_configs(cfg, specs, [budget], groups)
                cache.kv_cache_layout = cfg.cache_config.kv_cache_layout
                worker.initialize_from_config(cache)
                runner = worker.model_runner
                args.output.mkdir(parents=True, exist_ok=True)
                if getattr(args, "series", False):
                    capture_series(args, cfg, runner, cache, exchanges)
                else:
                    capture(args, cfg, runner, cache, args.delegates, exchanges)


def capture_series(args, cfg, runner, cache, exchanges):
    """Profile separate fresh batches without reloading weights or compiling again."""
    import gc
    from copy import copy
    from model_trace.graph.correlation import load_case
    from model_trace.vendor import plan

    checkpoint(args, "initialize_cache")
    root = args.output
    stats = dict(initialization=args.times, forwards={})
    previous = set()
    plan_file = root / "discovery" / "native_plan.json"
    for name in ("discovery", "baseline", "capture"):
        current = copy(args)
        current.output = root / name
        current.output.mkdir()
        current.last, current.times = perf_counter(), {}
        current.audit = "off" if name == "baseline" else None
        current.discover_native = name == "discovery"
        current.native_plan = plan_file if name == "capture" else None
        current.scenario = args.scenario.copy()
        current.finished_requests = previous
        current.request_prefix = name + "-"
        if "pod" in current.scenario:
            current.scenario["pod"]["calls"] = 0
        exchanges.clear()
        if current.allocations is not None:
            current.allocations.used.clear()
        print("Forward", name, flush=True)
        before = perf_counter()
        capture(current, cfg, runner, cache, args.delegates, exchanges)
        # No sampling in forward-only mode. Release the pending sampling
        # result and let execute_model retire these requests on the next step.
        runner.execute_model_state = None
        previous = {current.request_prefix + str(i) for i in range(args.tokens)}
        gc.collect()
        stats["forwards"][name] = dict(seconds=round(perf_counter()-before, 3),
            finished=len(current.finished_requests),
            timing=current.times)
        if current.discover_native:
            then = perf_counter()
            selected = plan(load_case(current.output))
            plan_file.write_text(json.dumps(selected, indent=2))
            stats["plan_seconds"] = round(perf_counter()-then, 3)
        (root / "series.json").write_text(json.dumps(stats, indent=2))
        if current.discover_native:
            # The first call initializes lazy model state. Stage one fresh request
            # batch outside profiling to grow the other UVA buffer slot, without
            # running the model, and retire it during the baseline.
            then = perf_counter()
            previous = stage_requests(current, cfg, runner, cache, previous)
            stats["staging_seconds"] = round(perf_counter()-then, 3)
        elif name == "baseline" and not selected:
            break


def stage_requests(args, cfg, runner, cache, previous):
    import torch
    from copy import copy

    staged = copy(args)
    staged.finished_requests = previous
    staged.request_prefix = "staging-"
    step = schedule_batch(cfg, cache, staged)
    with torch.inference_mode():
        runner.finish_requests(step)
        runner.add_requests(step)
        runner.block_tables.apply_staged_writes()
        torch.npu.synchronize()
    return set(step.num_scheduled_tokens)


@contextmanager
def triton_scopes(rec, launches, launch_stacks):
    """Record functional kernel launches even when no nn.Module is invoked."""
    import torch
    from triton.runtime.jit import JITFunction

    original = JITFunction.run
    signatures = {}

    def launch(kernel, *a, **kw):
        if kw.get("warmup"):
            return original(kernel, *a, **kw)
        import inspect
        from model_trace.recording.triton_graph import finish, record
        from torch.utils._python_dispatch import _disable_current_modes
        fn = kernel.fn
        path = f"{fn.__module__}.{fn.__name__}"
        index = len(launches)
        launch_stacks.append(rec.stack_id())
        names = getattr(kernel, "arg_names", ())
        if fn not in signatures:
            signatures[fn] = inspect.signature(fn)
        bound = signatures[fn].bind(*a, **{k:v for k,v in kw.items() if k in names})
        bound.apply_defaults()
        params = bound.arguments
        options = {k:v for k,v in kw.items() if k not in names and k not in ("grid", "warmup")}
        grid = kw["grid"]
        resolved = []
        if callable(grid):
            def resolve(meta):
                value = grid(meta)
                resolved.extend(map(int, value))
                return value
            kw["grid"] = resolve
        else:
            resolved.extend(map(int, grid))
        with _disable_current_modes():
            node = record(rec, kernel, index, launch_stacks[-1], params, options, resolved)
        launches.append({k: rec.ids.metadata(v, []) for k, v in params.items()
                         if isinstance(v, torch.Tensor)})
        with torch.profiler.record_function(f"MTTriton/{index}/{path}"):
            compiled = original(kernel, *a, **kw)
        finish(rec, node, compiled)
        return compiled

    with patch.object(JITFunction, "run", launch):
        yield


def capture(args, cfg, runner, cache, delegates, exchanges):
    import torch
    import torch_npu
    from model_trace.recording.dispatch import DispatchRecorder
    from model_trace.graph.execution import execution_graph
    from model_trace.trace_view import build

    model = runner.get_model()
    from model_trace.engine.discovery import discover_layers, module_roles_by_type
    layer_path, layers = discover_layers(model, args.resolved_model.num_hidden_layers)
    from vllm.distributed.parallel_state import get_pp_group
    from vllm.distributed.utils import get_pp_indices
    # Use the same group and partitioner as vLLM make_layers, including virtual ranks.
    pp = get_pp_group()
    start, end = get_pp_indices(len(layers), pp.rank_in_group, pp.world_size)
    args.scenario["layer_range"] = [start, end]
    attention = {}
    fia = {}
    groups = {}
    resources = {}

    launches = []
    launch_stacks = []
    batch_inputs = {}

    def remember_metadata(module, inputs, kwargs):
        if torch.compiler.is_compiling():
            return
        from model_trace.recording.dispatch import tensors
        for t in tensors((inputs, kwargs)):
            if t.is_floating_point() and t.ndim == 2 and t.shape[0] == args.scheduled:
                batch_inputs[rec.ids.metadata(t, [])["tensor_id"]] = 0
            elif not t.is_floating_point() and t.ndim in (1, 2) and t.shape[-1] == args.scheduled:
                batch_inputs[rec.ids.metadata(t, [])["tensor_id"]] = t.ndim - 1
        from vllm.forward_context import get_forward_context
        if args.parallel.ep > 1:
            from vllm_ascend.ascend_forward_context import _EXTRA_CTX
            method = _EXTRA_CTX.moe_comm_type
            if method is None:
                raise RuntimeError("Ascend did not select a MoE transport for this EP capture")
            args.scenario["ep_transport"] = method.name
            print("Native MoE transport:", method.name, flush=True)
            if method.name not in ("ALLGATHER", "MC2") and not (method.name == "FUSED_MC2" and "pod" in args.scenario):
                raise NotImplementedError(f"No single-device transport for {method.name}")
        current = get_forward_context().attn_metadata
        if isinstance(current, dict):
            resources.update(current)


    from model_trace.parallel.communication import MC2, MC2Transport, annotate
    transport = MC2Transport(args.parallel.ep, args.scenario["ep_rank"], args.enable_force_eplb)

    composites = []
    active = []

    class NativeRecorder(DispatchRecorder):
        def invoke(self, func, inputs, kwargs):
            if args.parallel.ep > 1 and str(func) in MC2:
                return transport.invoke(func, inputs, kwargs)
            return super().invoke(func, inputs, kwargs)

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            # Composite Python custom ops silence a dispatch mode on entry.
            # Observe their implementation instead of counting wrappers twice.
            if str(func) in delegates:
                token = _active_recorder.set(self)
                start = len(self.graph_nodes)
                scope = dict(id=len(composites), op=str(func), parent=active[-1] if active else None)
                composites.append(scope)
                active.append(scope["id"])
                try:
                    return func(*args, **(kwargs or {}))
                finally:
                    active.pop()
                    _active_recorder.reset(token)
                    scope["children"] = [n["id"] for n in self.graph_nodes[start:]
                                         if n["kind"] == "call_function" and "composite_id" not in n]
                    for child in self.graph_nodes[start:]:
                        if child["kind"] == "call_function":
                            child.setdefault("composite_id", scope["id"])
            if str(func) == "npu.npu_grouped_matmul.default" and (kwargs or {}).get("group_list") is not None:
                groups[len(self.records)] = kwargs["group_list"], kwargs.get("group_list_type", 0)
            if str(func) in ("npu.npu_fused_infer_attention_score_v2.default",
                              "npu.npu_fused_infer_attention_score.default"):
                fia[len(self.records)] = kwargs or {}
            if str(func) == "vllm.unified_attention_with_output.default":
                from vllm.forward_context import get_forward_context
                meta = get_forward_context().attn_metadata
                if isinstance(meta, dict) and self.modules and self.modules[-1] in meta:
                    attention[len(self.records)] = meta[self.modules[-1]]
            return super().__torch_dispatch__(func, types, args, kwargs)

    rec = NativeRecorder(model)
    rec.allocations = args.allocations
    rec.capture_stacks = True
    if getattr(args, "capture_controls", False):
        from model_trace.recording.controls import ControlCapture
        rec.controls = ControlCapture(
            per_tensor=(getattr(args, "control_limit_mib", None) or 4) << 20,
            budget=(getattr(args, "control_budget_mib", None) or 512) << 20)
    module_roles = module_roles_by_type(model)
    builders = sorted({type(b).__name__ for groups in runner.attn_groups
                       for g in groups for b in g.metadata_builders})
    step = schedule_batch(cfg, cache, args)
    incoming = None
    if args.parallel.pp_rank:
        incoming = model.make_empty_intermediate_tensors(
            batch_size=args.scheduled, dtype=cfg.model_config.dtype, device=runner.device)
        from safetensors.torch import load_file
        previous = load_file(str(args.pp_input))
        if previous.keys() != incoming.tensors.keys():
            raise ValueError("Pipeline tensor names differ")
        for name, tensor in incoming.tensors.items():
            src = previous[name]
            if src.shape != tensor.shape or src.dtype != tensor.dtype:
                raise ValueError(f"Pipeline tensor mismatch for {name}")
            tensor.copy_(src)
        args.scenario["pp_input_source"] = "safetensors"
        args.scenario["pp_input"] = {k: list(t.shape) for k, t in incoming.tensors.items()}
    checkpoint(args, "cache_and_requests")
    prof = torch_npu.profiler
    # Observe the outer call when compiled layers may be inlined by Dynamo.
    metadata_owner = layers[start] if cfg.model_config.enforce_eager else model
    audit = getattr(args, "audit", None)
    from model_trace.acceptance import audit_setup, collect, profiler_options
    options = audit_setup(args, prof) if audit else profiler_options(args.output, prof)
    with prof.profile(**options, activities=[prof.ProfilerActivity.CPU, prof.ProfilerActivity.NPU],
                      schedule=prof.schedule(wait=0, warmup=0, active=1, repeat=1),
                      record_shapes=True):
        if audit == "off":
            # Preserve only virtual MC2 exchange. No dispatch mode or hooks.
            from model_trace.acceptance import baseline_transport
            with baseline_transport(transport, args.parallel.ep):
                outgoing = runner.execute_model(step, intermediate_tensors=incoming)
        else:
            from model_trace.vendor import observe
            with (metadata_owner.register_forward_pre_hook(remember_metadata, with_kwargs=True),
                  rec.layers(layers, scopes=True), triton_scopes(rec, launches, launch_stacks), rec, observe(rec, args)):
                outgoing = runner.execute_model(step, intermediate_tensors=incoming)
        torch.npu.synchronize()
        checkpoint(args, "profile_step")
    if "pod" in args.scenario:
        stats = args.scenario["pod"]
        (args.output / "pod.json").write_text(json.dumps(stats, indent=2))
        print("POD verification", stats, flush=True)
        if not stats["calls"]:
            raise RuntimeError("No nonempty POD W4A4 calls during prefill")
    collect(args.output)
    if audit == "off":
        return
    if args.parallel.pp_rank < args.parallel.pp - 1:
        args.scenario["pp_output"] = {k: list(t.shape) for k, t in outgoing.tensors.items()}
        if args.pp_output:
            from safetensors.torch import save
            with args.pp_output.open("xb") as f:
                f.write(save({k: v.detach().cpu().contiguous().clone() for k, v in outgoing.tensors.items()}))
    actual = {n["layer"] for n in rec.graph_nodes if "layer" in n}
    if set(range(start, end)) != actual:
        if not cfg.model_config.enforce_eager:
            raise RuntimeError(
                f"Incomplete layer capture under compilation (expected [{start}, {end}), "
                f"observed {sorted(actual)}). Compiled graphs may inline module hooks. "
                "Use --enforce-eager explicitly to capture the eager execution path.")
        raise RuntimeError("Incomplete layer capture, check vLLM composite dispatch registration")
    checkpoint(args, "profiler_parse")
    batch = runner.execute_model_state.input_batch
    seq_lens = batch.seq_lens[:args.tokens].tolist()
    query_lens = batch.num_scheduled_tokens[:args.tokens].tolist()
    if seq_lens != [args.context + args.query_len] * args.tokens or query_lens != [args.query_len] * args.tokens:
        raise RuntimeError(f"Unexpected {args.phase} request lengths {seq_lens}, {query_lens}")
    planes = {}
    for name, meta in resources.items():
        if hasattr(meta, "seq_lens") and hasattr(meta, "slot_mapping"):
            planes[str(name)] = dict(builder_output=type(meta).__name__,
                                     seq_lens=meta.seq_lens.tolist(),
                                     slot_mapping=meta.slot_mapping.tolist())
            decode = getattr(meta, "decode", None)
            if getattr(decode, "cp_seq_len", None) is not None:
                planes[str(name)].update(local_kv_lens=decode.cp_seq_len,
                                         local_history_lens=decode.cp_history_seq_len,
                                         positions=decode.input_positions.tolist(),
                                         block_table=decode.block_table.tolist())
        elif getattr(meta, "non_spec_state_indices_tensor", None) is not None:
            planes[str(name)] = dict(builder_output=type(meta).__name__,
                                     seq_lens=seq_lens, cache_kind="recurrent",
                                     state_indices=meta.non_spec_state_indices_tensor.tolist())
        if str(name) in planes:
            for attr in ("num_prefills", "num_decodes", "num_decode_tokens"):
                if getattr(meta, attr, None) is not None:
                    planes[str(name)][attr] = int(getattr(meta, attr))
    counts = [(plane["num_prefills"], plane["num_decodes"]) for plane in planes.values()
              if "num_prefills" in plane and "num_decodes" in plane]
    if counts and any(pair != ((args.tokens, 0) if args.phase == "prefill" else (0, args.tokens))
                      for pair in counts):
        raise RuntimeError(f"Native attention selected different request phases: {set(counts)}")
    if args.parallel.cp > 1 and args.phase == "decode":
        local = [p["local_kv_lens"] for p in planes.values() if "local_kv_lens" in p]
        if not exchanges or not local or any(lens != local[0] for lens in local):
            raise RuntimeError("No verified native DCP exchange or inconsistent MLA metadata")
        args.scenario["dcp"] = dict(world_size=args.parallel.cp, rank=args.parallel.cp_rank,
                                    local_kv_lens=local[0], exchange_shapes=exchanges,
                                    interleave=cfg.parallel_config.cp_kv_cache_interleave_size,
                                    communication="symmetric_replicas")
    (args.output / "kv_metadata.json").write_text(json.dumps(planes))
    info = dict(composites=composites, python_stacks=list(rec.stacks), triton_stack_ids=launch_stacks, model=args.model.name, runner=type(runner).__name__,
                batch_inputs=batch_inputs, decoder_path=layer_path, metadata_builders=builders, dtype=str(cfg.model_config.dtype).removeprefix("torch."), quantization=cfg.model_config.quantization,
                cache_layout=cache.kv_cache_layout, cache_blocks=cache.num_blocks, tokens=args.tokens, context=args.context,
                phase=args.phase, query_len=args.query_len, scheduled_tokens=args.scheduled,
                virtual_tp=args.parallel.tp > 1, virtual_ep=args.parallel.ep > 1, native_routing="pod" not in args.scenario, captured_group_lists=len(groups), weights="dummy")
    for node in rec.graph_nodes:
        annotate(node, args.scenario)
        meta = attention.get(node.get("dispatch_id"))
        if meta is not None and getattr(meta, "seq_lens_list", None) is not None:
            q = [0, *meta.actual_seq_lengths_q]
            node["op_context"] = dict(source=type(meta).__name__, phase=args.phase,
                                      q_layout="TND", kv_layout="TND",
                                      q_lens=[b-a for a, b in zip(q, q[1:])],
                                      kv_lens=list(meta.seq_lens_list),
                                      block_size=cfg.cache_config.block_size,
                                      block_table=meta.block_tables.tolist(),
                                      slot_mapping=meta.slot_mapping.tolist())
        plane = planes.get(node.get("module"))
        if plane and plane.get("cache_kind") == "recurrent" and "attention" in node["op"]:
            node["op_context"] = dict(source=plane["builder_output"], phase=args.phase,
                                      cache_kind="recurrent", state_indices=plane["state_indices"],
                                      q_lens=query_lens, kv_lens=seq_lens,
                                      length_unit="logical_tokens")
        if node.get("dispatch_id") in fia:
            call = fia[node["dispatch_id"]]
            layout = call.get("input_layout", "BSH")
            lengths = call.get("actual_seq_kvlen", call.get("actual_seq_lengths_kv"))
            if lengths is not None:
                lengths = list(lengths)
                if layout == "TND":
                    lengths = [b-a for a, b in zip([0]+lengths, lengths)]
                ctx = dict(source="native_fia", phase=args.phase, q_layout=layout, kv_layout=layout,
                           q_lens=query_lens, kv_lens=lengths, global_kv_lens=seq_lens,
                           cp=args.parallel.cp, cp_rank=args.parallel.cp_rank)
                if call.get("block_table") is not None:
                    ctx.update(block_size=call["block_size"], block_table=call["block_table"].tolist())
                node["op_context"] = ctx
        if node["op"] == "vllm.dcp_a2a_fused.default":
            node["op_context"] = dict(source="native_dcp", group="dcp", world_size=args.parallel.cp,
                                      rank=args.parallel.cp_rank, communication="symmetric_replicas")
        if node.get("dispatch_id") in groups:
            group_list, kind = groups[node["dispatch_id"]]
            values = group_list.tolist()
            if kind in (0, 1):
                rows = values if kind == 1 else [b-a for a,b in zip([0]+values, values)]
                node["op_context"] = dict(group_rows=rows, weight_axes="GKN", source="native_group_list")
    if getattr(rec, "controls", None):
        rec.controls.export(args.output / "tensor_values.json")
    if rec.allocations is not None:
        rec.allocations.verify()
    if getattr(rec, "triton_ir", None):
        (args.output / "triton_ir.json").write_text(json.dumps(rec.triton_ir))
    graph = execution_graph(rec.schemas, config=args.resolved_model,
                            capture_method="torch_dispatch", **info,
                            runs=[dict(args.scenario, nodes=rec.graph_nodes)])
    (args.output / "execution_graph.json").write_text(json.dumps(graph, allow_nan=False))
    (args.output / "dispatch.json").write_text(json.dumps(dict(info, nodes=rec.nodes(), triton_launches=launches, module_roles=module_roles)))
    build(args.output, view="all" if args.artifacts else args.view)
    checkpoint(args, "export")
    (args.output / "timing.json").write_text(json.dumps(args.times, indent=2))
    print("Seconds", args.times)
