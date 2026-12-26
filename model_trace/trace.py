"""CPU FakeTensor tracing of a vLLM forward, with optional logical EP."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

from model_trace.cpu.registrations import register_native
from model_trace.engine.runner import model_dimensions
from model_trace.cpu.capture import capture_forward
from model_trace.parallel.routing import routing
import torch
from model_trace.graph.execution import execution_graph
from torch._subclasses.fake_tensor import FakeTensorMode


def inputs(n, context, phase):
    """One prompt with n positions, or n single-token decode requests."""
    ids = torch.empty(n, dtype=torch.long)
    positions = (torch.arange(context, context + n) if phase == "prefill"
                 else torch.full((n,), context, dtype=torch.long))
    return ids, positions


def run(args):
    if args.context is None:
        args.context = 0 if args.phase == "prefill" else 128
    args.stage = "native_registrations"
    register_native(args)
    args.stage = "vllm_import"
    import vllm
    from vllm.engine.arg_utils import EngineArgs
    from vllm.config import set_current_vllm_config
    from vllm.distributed import init_distributed_environment, initialize_model_parallel
    from vllm.distributed.parallel_state import destroy_model_parallel, destroy_distributed_environment
    from vllm.forward_context import set_forward_context
    from vllm.utils.torch_utils import set_default_torch_dtype
    from vllm.model_executor.model_loader.utils import get_model_architecture

    args.stage = "configuration"
    cfg = EngineArgs(model=str(args.model.resolve()), skip_tokenizer_init=True,
                     enforce_eager=True, enable_prefix_caching=False).create_engine_config()
    args.requested = list(getattr(cfg.model_config.hf_config, "architectures", None) or [])
    hf = model_dimensions(cfg.model_config)
    args.stage = "resolve_model"
    model_cls, args.architecture = get_model_architecture(cfg.model_config)
    args.resolved = f"{model_cls.__module__}.{model_cls.__qualname__}"
    args.stage = "validate"
    query = max(args.tokens) if args.phase == "prefill" else 1
    if args.context < 0 or args.context + query > cfg.model_config.max_model_len or min(args.tokens) < 1:
        raise ValueError("Invalid context length or token count")
    if not 0 <= args.rank < min(args.ep):
        raise ValueError("Invalid logical rank")
    virtual = any(ep > 1 for ep in args.ep)
    if virtual and not cfg.model_config.is_moe:
        raise ValueError("Logical EP requires a MoE model")
    args.stage = "backend"
    if cfg.device_config.device_type != "cpu" or (virtual and cfg.quant_config is not None):
        raise ValueError("Requires CPU vLLM; logical EP requires unquantized model")
    schemas = {}
    results = []
    args.stage = "parallel_setup"
    with TemporaryDirectory() as d, set_current_vllm_config(cfg):
        init_distributed_environment(world_size=1, rank=0, local_rank=0,
            distributed_init_method=Path(d, "store").as_uri(), backend="gloo")
        initialize_model_parallel(1, 1, backend="gloo")
        fake_mode = FakeTensorMode(allow_fallback_kernels=False)
        try:
            for n in args.tokens:
                for ep in args.ep:
                    moe = ep > 1
                    route = routing(hf.num_experts, hf.num_experts_per_tok, ep, n, args.rank) if moe else {}
                    cfg.compilation_config.static_forward_context.clear()
                    with (torch.no_grad(), set_default_torch_dtype(cfg.model_config.dtype),
                          fake_mode, torch.device("cpu"),
                          ExitStack() as adapters):
                        args.stage = "model_init"
                        if moe:
                            from model_trace.cpu.experts import Experts, virtual_experts
                            virtual_experts(adapters, model_cls, route, ep)
                        model = model_cls(vllm_config=cfg).eval()
                        if moe and not any(isinstance(layer, Experts) for layer in model.modules()):
                            raise ValueError("Model did not use the requested logical EP factory")
                        ids, pos = inputs(n, args.context, args.phase)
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
                            node["origin"] = "synthetic_ep" if node["op"].startswith("model_trace.") else "cpu_fx"
                            if session and node["op"] in session.verified:
                                node["origin"] = "validated_fake"
                        results.append(dict(tokens=n, ep=ep, dp=ep, rank=args.rank,
                            phase=args.phase, global_batch=n*ep, context=args.context, route=route, nodes=nodes,
                            parameter_bytes=sum(p.numel()*p.element_size() for p in getattr(model, "model", model).parameters())))
        finally:
            destroy_model_parallel()
            destroy_distributed_environment()
    return execution_graph(schemas, phase=args.phase, config=hf, model=model_cls.__name__, vllm=vllm.__version__, torch=torch.__version__,
                scope="CPU fake forward; no attention metadata, scheduler, logits or kernels",
                adaptation="cyclic synthetic EP" if virtual else "native model forward",
                runs=results)


if __name__ == "__main__":
    from model_trace.auto_trace import main
    main()
