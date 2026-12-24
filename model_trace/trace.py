"""Offline CPU trace of a vLLM forward, with optional logical EP."""
import argparse
import json
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
from tempfile import TemporaryDirectory

from model_trace.bundled import QWEN_DEMO
from model_trace.cpu.capture import capture_forward
from model_trace.cpu.timeline import write_trace
from model_trace.parallel.routing import routing
from model_trace.cpu.report import analyze, render
import torch
from model_trace.graph.execution import execution_graph
from torch._subclasses.fake_tensor import FakeTensorMode


# Meta-only operators have no numerical fallback.
lib = torch.library.Library("model_trace", "DEF")
lib.define("routed_experts(Tensor x, Tensor w13, Tensor w2, Tensor scores, Tensor indices) -> Tensor")
lib.impl("routed_experts", lambda x, w13, w2, scores, indices: x.new_empty(x.shape), "Meta")
lib.define("dispatch(Tensor x, Tensor gate, int rows) -> Tensor")
lib.define("grouped_mm(Tensor x, Tensor w) -> Tensor")
lib.define("swiglu(Tensor x) -> Tensor")
lib.define("combine(Tensor x, Tensor gate) -> Tensor")
lib.impl("dispatch", lambda x, gate, rows: x.new_empty((rows, x.size(1))), "Meta")
lib.impl("grouped_mm", lambda x, w: x.new_empty((x.size(0), w.size(1))), "Meta")
lib.impl("swiglu", lambda x: x.new_empty((x.size(0), x.size(1)//2)), "Meta")
lib.impl("combine", lambda x, gate: x.new_empty((gate.size(0), x.size(1))), "Meta")


class Experts(torch.nn.Module):
    def __init__(self, route, *, hidden_size, intermediate_size, gate, **kw):
        super().__init__()
        if kw["shared_experts"] is not None or kw["quant_config"] is not None:
            raise ValueError("Shared experts and quantization are unsupported")
        self.gate = gate
        e, h, m = len(route["expert_tokens"]), hidden_size, intermediate_size
        self.rows = sum(route["expert_tokens"])
        self.up = torch.nn.Parameter(torch.empty(e, 2*m, h))
        self.down = torch.nn.Parameter(torch.empty(e, h, m))

    def forward(self, hidden_states, router_logits):
        op = torch.ops.model_trace
        gate = self.gate(router_logits)[0]
        x = op.dispatch(hidden_states, gate, self.rows)
        x = op.swiglu(op.grouped_mm(x, self.up))
        return op.combine(op.grouped_mm(x, self.down), gate)


def layer_scope(index, forward):
    def wrapped(*args, **kwargs):
        with torch.profiler.record_function(f"decoder.layer.{index:02d}"):
            return forward(*args, **kwargs)
    return wrapped


def profile_forward(model, ids, pos, run, pid, path):
    """Capture just the eager fake forward, outside the FX tracer."""
    label = (f"CPU FakeTensor | EP{run['ep']} DP{run['dp']} | "
             f"rank {run['rank']} | {run['tokens']} tokens")
    with ExitStack() as stack:
        for i, layer in enumerate(getattr(getattr(model, "model", None), "layers", ())):
            stack.enter_context(patch.object(layer, "forward", layer_scope(i, layer.forward)))
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],
                                    record_shapes=True) as prof:
            with torch.profiler.record_function(label):
                model(ids, pos)
    prof.export_chrome_trace(str(path))
    events = json.loads(path.read_text(encoding="utf-8"))["traceEvents"]
    root = next(e for e in events if e.get("name") == label and e["ph"] == "X")
    root.setdefault("args", {}).update({k: run[k] for k in
        ("tokens", "ep", "dp", "rank", "global_batch", "context")})
    start = root["ts"]
    yield dict(ph="M", name="process_name", pid=pid, tid=0, args=dict(name=label))
    tids = {root["tid"]: pid * 10000 + 1}
    yield dict(ph="M", name="thread_name", pid=pid, tid=tids[root["tid"]],
               args=dict(name="Forward · CPU shape execution"))
    for e in events:
        if (e["ph"] == "X" and e.get("cat") in ("cpu_op", "user_annotation")
                and start <= e["ts"] < start + root["dur"]):
            # Independent passes share a visual origin, not a wall clock.
            tid = tids.setdefault(e["tid"], pid * 10000 + len(tids) + 1)
            e.update(pid=pid, tid=tid, ts=round(e["ts"] - start, 3))
            yield e


def fake_routed_experts(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
    """Model-independent fallback only for the unpacked routed expert kernel."""
    if shared_experts is not None or x.shape[-1] != layer.w2_weight.shape[-2]:
        raise NotImplementedError("No shape contract for shared or padded routed experts")
    return torch.ops.model_trace.routed_experts(
        x, layer.w13_weight, layer.w2_weight, topk_weights, topk_ids)


def run(args):
    import vllm
    from vllm.engine.arg_utils import EngineArgs
    from vllm.config import set_current_vllm_config
    from vllm.distributed import init_distributed_environment, initialize_model_parallel
    from vllm.distributed.parallel_state import destroy_model_parallel, destroy_distributed_environment
    from vllm.forward_context import set_forward_context
    from vllm.utils.torch_utils import set_default_torch_dtype
    from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
    from vllm.model_executor.model_loader.utils import get_model_architecture

    args.stage = "configuration"
    cfg = EngineArgs(model=str(args.model.resolve()), skip_tokenizer_init=True,
                     enforce_eager=True, enable_prefix_caching=False).create_engine_config()
    hf = cfg.model_config.hf_text_config
    args.stage = "resolve_model"
    model_cls, args.architecture = get_model_architecture(cfg.model_config)
    args.resolved = f"{model_cls.__module__}.{model_cls.__qualname__}"
    args.stage = "validate"
    if not 0 <= args.context < hf.max_position_embeddings or min(args.tokens) < 1:
        raise ValueError('Invalid context length or token count')
    moe = any(ep != 1 for ep in args.ep)
    args.stage = "ep_adapter"
    if moe and hf.model_type != "qwen3_moe":
        raise ValueError("Logical EP > 1 requires a verified adapter; try --ep 1")
    args.stage = "backend"
    if cfg.device_config.device_type != "cpu" or (moe and cfg.quant_config is not None):
        raise ValueError("Requires CPU vLLM; logical EP requires unquantized model")
    schemas = {}
    results = []
    events = []
    args.stage = "parallel_setup"
    with TemporaryDirectory() as d, set_current_vllm_config(cfg):
        init_distributed_environment(world_size=1, rank=0, local_rank=0,
            distributed_init_method=Path(d, "store").as_uri(), backend="gloo")
        initialize_model_parallel(1, 1, backend="gloo")
        fake_mode = FakeTensorMode(allow_fallback_kernels=False)
        try:
            for n in args.tokens:
                for ep in args.ep:
                    if not moe and (ep != 1 or args.rank != 0):
                        raise ValueError("Single rank requires --ep 1 --rank 0")
                    route = routing(hf.num_experts, hf.num_experts_per_tok, ep, n, args.rank) if moe else {}
                    group = SimpleNamespace(device_group=SimpleNamespace(size=lambda: ep))
                    cfg.compilation_config.static_forward_context.clear()
                    with (torch.no_grad(), set_default_torch_dtype(cfg.model_config.dtype),
                          fake_mode, torch.device("cpu"),
                          ExitStack() as adapters):
                        args.stage = "model_init"
                        if not moe:
                            from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import UnquantizedFusedMoEMethod
                            adapters.enter_context(patch.object(UnquantizedFusedMoEMethod,
                                                               "forward_native", fake_routed_experts))
                        if moe:
                            from vllm.model_executor.models import qwen3_moe as qwen
                            adapters.enter_context(patch.object(qwen, "get_ep_group", return_value=group))
                            adapters.enter_context(patch.object(qwen, "FusedMoEFactory",
                                                                lambda **kw: Experts(route, **kw)))
                        with ExitStack() as init:
                            if args.architecture == "DeepseekV41ForCausalLM" and not torch.cuda.is_available():
                                from model_trace.cpu.fake_runtime import dsv41_initialization
                                args.runtime_rules = ["fake_dtype_conversion", "cpu_stream_event", "shape_fp8_linear"]
                                dsv41_initialization(init)
                            model = model_cls(vllm_config=cfg).eval()
                        for layer in model.modules():
                            if isinstance(layer, LinearBase) and isinstance(layer.quant_method, UnquantizedLinearMethod):
                                layer.cpu_linear = torch.nn.functional.linear
                        ids = torch.empty(n, dtype=torch.long)
                        pos = torch.full((n,), args.context, dtype=torch.long)
                        with set_forward_context(attn_metadata=None, vllm_config=cfg,
                                                 num_tokens=n, skip_compiled=True):
                            args.stage = "forward"
                            session = getattr(args, "adaptation", None)
                            if session is None:
                                nodes = capture_forward(model, ids, pos, schema_table=schemas)
                            else:
                                nodes = session.execute(lambda: capture_forward(model, ids, pos, schema_table=schemas))
                        args.stage = "analysis"
                        for node in nodes:
                            node.pop("source", None)
                            node["origin"] = ("synthetic_ep" if moe else "shape_rule") if node["op"].startswith("model_trace.") else "cpu_fx"
                            if node["op"].startswith("vllm_trace.fp8_linear"):
                                node["origin"] = "shape_rule"
                            if session and node["op"] in session.verified:
                                node["origin"] = "validated_fake"
                        results.append(dict(tokens=n, ep=ep, dp=ep, rank=args.rank,
                            global_batch=n*ep, context=args.context, route=route, nodes=nodes,
                            parameter_bytes=sum(p.numel()*p.element_size() for p in getattr(model, "model", model).parameters())))
                        analyze(results[-1], hf, torch.empty(0).element_size())
                        with set_forward_context(attn_metadata=None, vllm_config=cfg,
                                                 num_tokens=n, skip_compiled=True):
                            args.stage = "profile"
                            events.extend(profile_forward(model, ids, pos, results[-1],
                                                          len(results), Path(d, "cpu.json")))
                        print(f"EP={ep} tokens={n} nodes={len(nodes)}", flush=True)
        finally:
            destroy_model_parallel()
            destroy_distributed_environment()
    write_trace(args.profile_out, dict(traceEvents=events, displayTimeUnit="ms",
        timing="Independent CPU FakeTensor forwards aligned at zero; not device latency",
        model=model_cls.__name__, vllm=vllm.__version__, torch=torch.__version__), args.timing)
    return execution_graph(schemas, config=hf, model=model_cls.__name__, vllm=vllm.__version__, torch=torch.__version__,
                scope="CPU fake forward; no attention metadata, scheduler, logits or kernels",
                adaptation="cyclic synthetic EP" if moe else "native model forward",
                runs=results)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=QWEN_DEMO)
    p.add_argument("--ep", nargs="+", type=int, default=[8, 64])
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--tokens", nargs="+", type=int, default=[4, 64])
    p.add_argument("--context", type=int, default=128)
    p.add_argument("--out", type=Path, default=Path("graph.json"), help="Static FX graph JSON")
    p.add_argument("--profile-out", type=Path, help="Chrome Trace Event JSON")
    p.add_argument("--timing", choices=["static", "cpu"], default="static")
    args = p.parse_args()
    if args.out.suffix != '.json':
        p.error('--out must end in .json')
    if args.profile_out is None:
        args.profile_out = args.out.with_name("trace.json" if args.out.name == "graph.json"
                                              else args.out.stem + ".trace.json")
        if args.timing == "cpu":
            args.profile_out = args.profile_out.with_suffix(".cpu.json")
    if args.profile_out.suffix != ".json" or args.profile_out.resolve() == args.out.resolve():
        p.error("--profile-out must be a distinct JSON path")
    data = run(args)
    args.out.with_suffix('.html').write_text(render(data), encoding='utf-8')
    args.out.write_text(json.dumps(data, indent=2), encoding="utf-8")





if __name__ == "__main__":
    main()
