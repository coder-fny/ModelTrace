"""Run one physical vLLM Ascend worker with a logical expert group."""
import json
import tempfile
from time import perf_counter
from pathlib import Path
from dataclasses import replace
from unittest.mock import patch
from contextlib import contextmanager


@contextmanager
def virtual_ep(p, route):
    from vllm.distributed import parallel_state as ps
    from vllm.model_executor.layers.fused_moe.config import FusedMoEParallelConfig as PC
    if p.ep == 1:
        yield []
        return
    base = PC.make
    rank = p.rank % p.ep

    def make(*args, **kw):
        return replace(base(*args, **kw), ep_size=p.ep, ep_rank=rank, use_ep=True)

    from model_trace.virtual import VirtualGroup
    from vllm_ascend.ops.fused_moe.token_dispatcher import TokenDispatcherWithAllGather as Dispatcher
    observed = []
    group = VirtualGroup(p.ep, rank)
    dispatch = Dispatcher.token_dispatch

    def incoming(self, token_dispatch_input):
        batch = token_dispatch_input
        ids = group.local_ids(batch.topk_ids, route["expert_tokens"])
        result = dispatch(self, replace(batch, topk_ids=ids))
        observed.append(result.group_list)
        return result

    from vllm_ascend.ops.fused_moe import moe_comm_method as comm
    with (patch.object(ps, "_EP", group), patch.object(Dispatcher, "token_dispatch", incoming), patch.object(PC, "make", staticmethod(make)),
          patch.object(comm, "MC2CommImpl", comm.AllGatherCommImpl),
          patch.object(comm, "AlltoAllCommImpl", comm.AllGatherCommImpl)):
        yield observed


def run(args):
    args.times = {}
    args.last = perf_counter()
    # Observe registrations before importing the platform plugin. Use the
    # registered eager callable for composite forwards, never a copied model.
    from torch.library import Library
    original = Library.impl
    delegates = {}

    def register(lib, op_name, fn, *a, **kw):
        result = original(lib, op_name, fn, *a, **kw)
        key = kw.get("dispatch_key", a[0] if a else "")
        if lib.ns == "vllm" and "_forward" in str(op_name) and key == "PrivateUse1":
            delegates[f"vllm.{op_name}.default"] = fn
        return result

    with patch.object(Library, "impl", register):
        _run(args, delegates)


def checkpoint(args, phase):
    now = perf_counter()
    args.times[phase] = round(now - args.last, 3)
    args.last = now


def _run(args, delegates):
    from vllm.engine.arg_utils import EngineArgs
    from vllm.config import set_current_vllm_config
    from vllm_ascend.worker.worker import NPUWorker
    from vllm.v1.core.kv_cache_planning import get_global_kv_cache_groups, get_kv_cache_configs
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        data = json.loads((args.model / "config.json").read_text())
        data.pop("quantization_config", None)
        (path / "config.json").write_text(json.dumps(data))
        length = max(512, args.context + 1)
        cfg = EngineArgs(model=tmp, tokenizer=str(args.model.resolve()), dtype="bfloat16", skip_tokenizer_init=True,
            language_model_only=True, enforce_eager=True, load_format="dummy", max_model_len=length,
            max_num_batched_tokens=length, max_num_seqs=args.tokens,
            enable_prefix_caching=False).create_engine_config()
        with set_current_vllm_config(cfg):
            worker = NPUWorker(vllm_config=cfg, local_rank=0, rank=0,
                distributed_init_method=(path/"store").as_uri(), is_driver_worker=True)
            worker.init_device()
            from model_trace.virtual import partition_worker, tensor_parallel
            with (tensor_parallel(cfg, args.parallel),
                  partition_worker(cfg, worker.model_runner, args.parallel),
                  virtual_ep(args.parallel, args.scenario["route"]) as observed):
                checkpoint(args, "imports_and_worker")
                worker.load_model()
                from vllm.platforms import current_platform
                current_platform.update_block_size_for_backend(cfg)
                checkpoint(args, "load_model")
                specs = [worker.get_kv_cache_spec()]
                from vllm.v1.attention.backends.utils import resolve_kv_cache_layout
                layout = resolve_kv_cache_layout(cfg, [worker.get_supported_kv_cache_layouts()], specs[0].values())
                groups = get_global_kv_cache_groups(cfg, specs)
                cfg.adjust_dcp_kv_cache_interleave_size(groups)
                worker.set_kv_cache_layout(layout.name, cfg.parallel_config.cp_kv_cache_interleave_size)
                cache, = get_kv_cache_configs(cfg, specs, [2 << 30], groups)
                cache.kv_cache_layout = cfg.cache_config.kv_cache_layout
                worker.initialize_from_config(cache)
                runner = worker.model_runner
                args.output.mkdir(parents=True, exist_ok=True)
                capture(args, cfg, runner, cache, delegates, observed)
                print("OK", type(runner), cache.num_blocks)


@contextmanager
def triton_scopes(rec, launches, launch_stacks):
    """Record functional kernel launches even when no nn.Module is invoked."""
    import torch
    from triton.runtime.jit import JITFunction

    original = JITFunction.run

    def launch(kernel, *a, **kw):
        fn = kernel.fn
        path = f"{fn.__module__}.{fn.__name__}"
        index = len(launches)
        launch_stacks.append(rec.stack_id())
        names = getattr(kernel, "arg_names", ())
        params = dict(zip(names, a))
        params.update(kw)
        launches.append({k: rec.ids.metadata(v, []) for k, v in params.items()
                         if isinstance(v, torch.Tensor)})
        with torch.profiler.record_function(f"MTTriton/{index}/{path}"):
            return original(kernel, *a, **kw)

    with patch.object(JITFunction, "run", launch):
        yield


def capture(args, cfg, runner, cache, delegates, observed):
    import torch
    import torch_npu
    from model_trace.dispatch import DispatchRecorder
    from model_trace.execution import execution_graph
    from model_trace.trace_view import build

    model = runner.get_model()
    from model_trace.discovery import discover_layers, module_roles_by_type
    layer_path, layers = discover_layers(model, cfg.model_config.hf_text_config.num_hidden_layers)
    from vllm.distributed.utils import get_pp_indices
    start, end = get_pp_indices(len(layers), args.parallel.pp_rank, args.parallel.pp)
    args.scenario["layer_range"] = [start, end]
    attention = {}
    resources = {}

    launches = []
    launch_stacks = []
    batch_inputs = {}

    def remember_metadata(module, inputs, kwargs):
        from model_trace.dispatch import tensors
        for t in tensors((inputs, kwargs)):
            if t.is_floating_point() and t.ndim == 2 and t.shape[0] == args.tokens:
                batch_inputs[rec.ids.metadata(t, [])["tensor_id"]] = 0
            elif not t.is_floating_point() and t.ndim in (1, 2) and t.shape[-1] == args.tokens:
                batch_inputs[rec.ids.metadata(t, [])["tensor_id"]] = t.ndim - 1
        from vllm.forward_context import get_forward_context
        current = get_forward_context().attn_metadata
        if isinstance(current, dict):
            resources.update(current)


    class NativeRecorder(DispatchRecorder):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            # Composite Python custom ops silence a dispatch mode on entry.
            # Observe their implementation instead of counting wrappers twice.
            if str(func) in delegates:
                with self:
                    return delegates[str(func)](*args, **(kwargs or {}))
            if str(func) == "vllm.unified_attention_with_output.default":
                from vllm.forward_context import get_forward_context
                meta = get_forward_context().attn_metadata
                if isinstance(meta, dict) and self.modules and self.modules[-1] in meta:
                    attention[len(self.records)] = meta[self.modules[-1]]
            return super().__torch_dispatch__(func, types, args, kwargs)

    rec = NativeRecorder(model)
    rec.capture_stacks = True
    module_roles = module_roles_by_type(model)
    builders = sorted({type(b).__name__ for groups in runner.attn_groups
                       for g in groups for b in g.metadata_builders})
    print("Metadata builders:", builders, "Composite forwards:", sorted(delegates))
    step = decode_batch(cfg, cache, args)
    incoming = None
    if args.parallel.pp_rank:
        incoming = model.make_empty_intermediate_tensors(
            batch_size=args.tokens, dtype=cfg.model_config.dtype, device=runner.device)
        if args.pp_input:
            from safetensors.torch import load_file
            previous = load_file(str(args.pp_input))
            if previous.keys() != incoming.tensors.keys():
                raise ValueError("Pipeline tensor names differ")
            for name, tensor in incoming.tensors.items():
                src = previous[name]
                if src.shape != tensor.shape or src.dtype != tensor.dtype:
                    raise ValueError(f"Pipeline tensor mismatch for {name}")
                tensor.copy_(src)
        else:
            for tensor in incoming.tensors.values():
                tensor.zero_()
        args.scenario["pp_input_source"] = "safetensors" if args.pp_input else "zeros"
        args.scenario["pp_input"] = {k: list(t.shape) for k, t in incoming.tensors.items()}
    checkpoint(args, "cache_and_requests")
    prof = torch_npu.profiler
    with prof.profile(activities=[prof.ProfilerActivity.CPU, prof.ProfilerActivity.NPU],
                      schedule=prof.schedule(wait=0, warmup=0, active=1, repeat=1),
                      record_shapes=True) as pr:
        with (layers[start].register_forward_pre_hook(remember_metadata, with_kwargs=True),
              rec.layers(layers, scopes=True), triton_scopes(rec, launches, launch_stacks), rec):
            outgoing = runner.execute_model(step, intermediate_tensors=incoming)
        torch.npu.synchronize()
        checkpoint(args, "profile_step")
    if args.parallel.ep > 1:
        if not observed or any(t.tolist() != args.scenario["route"]["expert_tokens"] for t in observed):
            raise RuntimeError("Local routing does not match the requested virtual EP load")
    if args.parallel.pp_rank < args.parallel.pp - 1:
        args.scenario["pp_output"] = {k: list(t.shape) for k, t in outgoing.tensors.items()}
        if args.pp_output:
            from safetensors.torch import save
            with args.pp_output.open("xb") as f:
                f.write(save({k: v.detach().cpu().contiguous().clone() for k, v in outgoing.tensors.items()}))
    actual = {n["layer"] for n in rec.graph_nodes if "layer" in n}
    if set(range(start, end)) != actual:
        raise RuntimeError("Incomplete layer capture, check vLLM composite dispatch registration")
    pr.export_chrome_trace(str((args.output / "trace.json").resolve()))
    checkpoint(args, "profiler_parse")
    batch = runner.execute_model_state.input_batch
    seq_lens = batch.seq_lens[:args.tokens].tolist()
    query_lens = batch.num_scheduled_tokens[:args.tokens].tolist()
    if seq_lens != [args.scenario["local_context"] + 1] * args.tokens or query_lens != [1] * args.tokens:
        raise RuntimeError(f"Unexpected decode request lengths {seq_lens}, {query_lens}")
    planes = {}
    for name, meta in resources.items():
        if hasattr(meta, "seq_lens") and hasattr(meta, "slot_mapping"):
            planes[str(name)] = dict(builder_output=type(meta).__name__,
                                     seq_lens=meta.seq_lens.tolist(),
                                     slot_mapping=meta.slot_mapping.tolist())
        elif getattr(meta, "non_spec_state_indices_tensor", None) is not None:
            planes[str(name)] = dict(builder_output=type(meta).__name__,
                                     seq_lens=seq_lens, cache_kind="recurrent",
                                     state_indices=meta.non_spec_state_indices_tensor.tolist())
    (args.output / "kv_metadata.json").write_text(json.dumps(planes))
    print("KV resources:", len(planes), list(planes.items())[:1])
    info = dict(python_stacks=list(rec.stacks), triton_stack_ids=launch_stacks, model=args.model.name, runner=type(runner).__name__,
                batch_inputs=batch_inputs, decoder_path=layer_path, metadata_builders=builders, dtype="bfloat16", quantization=None,
                cache_layout=cache.kv_cache_layout, cache_blocks=cache.num_blocks, tokens=args.tokens, context=args.context,
                virtual_tp=args.parallel.tp > 1, virtual_ep=args.parallel.ep > 1, verified_dispatches=len(observed), weights="dummy")
    for node in rec.graph_nodes:
        if args.parallel.tp > 1 and node["op"] in (
                "vllm.all_reduce.default", "vllm.all_gather.default", "vllm.reduce_scatter.default",
                "vllm.ascend_sp_reduce_scatter_impl.default"):
            node["op_context"] = dict(source="simulated", group="tp", world_size=args.parallel.tp,
                                      rank=args.parallel.tp_rank, assumption="symmetric_replicas")
        meta = attention.get(node.get("dispatch_id"))
        if meta is not None and getattr(meta, "seq_lens_list", None) is not None:
            q = [0, *meta.actual_seq_lengths_q]
            node["op_context"] = dict(source=type(meta).__name__, phase="decode",
                                      q_layout="TND", kv_layout="TND",
                                      q_lens=[b-a for a, b in zip(q, q[1:])],
                                      kv_lens=list(meta.seq_lens_list),
                                      block_size=cfg.cache_config.block_size,
                                      block_table=meta.block_tables.tolist(),
                                      slot_mapping=meta.slot_mapping.tolist())
        plane = planes.get(node.get("module"))
        if plane and plane.get("cache_kind") == "recurrent" and "attention" in node["op"]:
            node["op_context"] = dict(source=plane["builder_output"], phase="decode",
                                      cache_kind="recurrent", state_indices=plane["state_indices"],
                                      q_lens=query_lens, kv_lens=seq_lens,
                                      length_unit="logical_tokens")
        if args.parallel.cp > 1 and "kv_lens" in node.get("op_context", {}):
            node["op_context"].update(global_context=args.context, cp_rank=args.parallel.cp_rank,
                                      history_range=args.scenario["history_range"], cp=args.parallel.cp,
                                      cp_mode="local_history_replicated_query")
        if observed and "grouped_matmul" in node["op"]:
            node["op_context"] = dict(group_rows=args.scenario["route"]["expert_tokens"],
                                      weight_axes="GKN", source="simulated")
    graph = execution_graph(rec.schemas, config=cfg.model_config.hf_text_config,
                            capture_method="torch_dispatch", **info,
                            runs=[dict(args.scenario, nodes=rec.graph_nodes)])
    (args.output / "execution_graph.json").write_text(json.dumps(graph, allow_nan=False))
    (args.output / "dispatch.json").write_text(json.dumps(dict(info, nodes=rec.nodes(), triton_launches=launches, module_roles=module_roles)))
    build(args.output)
    checkpoint(args, "export")
    (args.output / "timing.json").write_text(json.dumps(args.times, indent=2))
    print("Seconds", args.times)


def decode_batch(cfg, cache, args):
    from vllm import SamplingParams
    from vllm.v1.request import Request
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.kv_cache_utils import generate_scheduler_kv_cache_config, resolve_kv_cache_block_sizes
    from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
    from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput

    register_all_kvcache_specs(cfg)
    scheduler_cache = generate_scheduler_kv_cache_config([cache])
    sizes = resolve_kv_cache_block_sizes(scheduler_cache, cfg)
    manager = KVCacheManager(scheduler_cache, cfg.model_config.max_model_len,
                             *sizes, enable_caching=False)
    context = args.scenario["local_context"]
    step = SchedulerOutput.make_empty()
    for i in range(args.tokens):
        prompt = [i] * max(1, context)
        req = Request(str(i), prompt, SamplingParams(max_tokens=1, temperature=0), None)
        if manager.allocate_slots(req, context + 1) is None:
            raise RuntimeError("Insufficient native KV blocks for this scenario")
        req.num_computed_tokens = context
        blocks = manager.get_block_ids(req.request_id)
        step.scheduled_new_reqs.append(NewRequestData.from_request(req, blocks, prompt))
        step.num_scheduled_tokens[req.request_id] = 1
    step.total_num_scheduled_tokens = args.tokens
    return step
