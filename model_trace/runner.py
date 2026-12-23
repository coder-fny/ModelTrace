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
            with virtual_ep(args.parallel, args.scenario["route"]) as observed:
                checkpoint(args, "imports_and_worker")
                worker.load_model()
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
def triton_scopes():
    """Record functional kernel launches even when no nn.Module is invoked."""
    import torch
    from triton.runtime.jit import JITFunction

    original = JITFunction.run

    def launch(kernel, *a, **kw):
        fn = kernel.fn
        path = f"{fn.__module__}.{fn.__name__}"
        with torch.profiler.record_function("MTTriton/" + path):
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
    layers, = [m for path, m in model.named_modules() if path.split(".")[-1] == "layers"
               and len(m) == cfg.model_config.hf_text_config.num_hidden_layers]
    attention = {}
    resources = {}

    def remember_metadata(module, inputs):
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
    builders = sorted({type(b).__name__ for groups in runner.attn_groups
                       for g in groups for b in g.metadata_builders})
    print("Metadata builders:", builders, "Composite forwards:", sorted(delegates))
    step = decode_batch(cfg, cache, args)
    checkpoint(args, "cache_and_requests")
    prof = torch_npu.profiler
    with prof.profile(activities=[prof.ProfilerActivity.CPU, prof.ProfilerActivity.NPU],
                      schedule=prof.schedule(wait=0, warmup=0, active=1, repeat=1),
                      record_shapes=True) as pr:
        with (layers[0].register_forward_pre_hook(remember_metadata),
              rec.layers(layers, scopes=True), triton_scopes(), rec):
            runner.execute_model(step)
        torch.npu.synchronize()
        checkpoint(args, "profile_step")
    if args.parallel.ep > 1:
        if not observed or any(t.tolist() != args.scenario["route"]["expert_tokens"] for t in observed):
            raise RuntimeError("Local routing does not match the requested virtual EP load")
    actual = {n.get("layer") for n in rec.graph_nodes}
    if not set(range(len(layers))).issubset(actual):
        raise RuntimeError("Incomplete layer capture, check vLLM composite dispatch registration")
    pr.export_chrome_trace(str((args.output / "trace.json").resolve()))
    checkpoint(args, "profiler_parse")
    planes = {}
    for name, meta in resources.items():
        if hasattr(meta, "seq_lens") and hasattr(meta, "slot_mapping"):
            planes[str(name)] = dict(builder_output=type(meta).__name__,
                                     seq_lens=meta.seq_lens.tolist(),
                                     slot_mapping=meta.slot_mapping.tolist())
    (args.output / "kv_metadata.json").write_text(json.dumps(planes))
    print("KV resources:", len(planes), list(planes.items())[:1])
    info = dict(model=args.model.name, runner=type(runner).__name__,
                metadata_builders=builders, dtype="bfloat16", quantization=None,
                cache_layout=cache.kv_cache_layout, cache_blocks=cache.num_blocks, tokens=args.tokens, context=args.context,
                virtual_ep=args.parallel.ep > 1, verified_dispatches=len(observed), weights="dummy")
    for node in rec.graph_nodes:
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
        if observed and "grouped_matmul" in node["op"]:
            node["op_context"] = dict(group_rows=args.scenario["route"]["expert_tokens"],
                                      weight_axes="GKN", source="simulated")
    graph = execution_graph(rec.schemas, config=cfg.model_config.hf_text_config,
                            capture_method="torch_dispatch", **info,
                            runs=[dict(args.scenario, nodes=rec.graph_nodes)])
    (args.output / "execution_graph.json").write_text(json.dumps(graph, allow_nan=False))
    (args.output / "dispatch.json").write_text(json.dumps(dict(info, nodes=rec.nodes())))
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
    step = SchedulerOutput.make_empty()
    for i in range(args.tokens):
        prompt = [i] * max(1, args.context)
        req = Request(str(i), prompt, SamplingParams(max_tokens=1, temperature=0), None)
        if manager.allocate_slots(req, args.context + 1) is None:
            raise RuntimeError("Insufficient native KV blocks for this scenario")
        req.num_computed_tokens = args.context
        blocks = manager.get_block_ids(req.request_id)
        step.scheduled_new_reqs.append(NewRequestData.from_request(req, blocks, prompt))
        step.num_scheduled_tokens[req.request_id] = 1
    step.total_num_scheduled_tokens = args.tokens
    return step
