"""Import a single vllm serve command without dispatching the server."""
import shlex
from pathlib import Path


def split_command(text):
    # Remove shell line continuations but never evaluate a script or expand variables.
    text = text.replace("\\\r\n", "").replace("\\\n", "").strip()
    lexer = shlex.shlex(text, posix=True, punctuation_chars=";&|<>()")
    lexer.whitespace_split = True
    words = list(lexer)
    if (len(words) < 3 or Path(words[0]).name != "vllm" or words[1] != "serve"
            or any((w and w[0] in ";&|<>()") or "$" in w or "`" in w for w in words)):
        raise ValueError("Expected one literal vllm serve command with resolved paths and no shell operators")
    return words[1:]


def parse_engine(text):
    argv = split_command(text)
    from vllm.entrypoints.cli.serve import ServeSubcommand
    from vllm.utils.argparse_utils import FlexibleArgumentParser
    from vllm.engine.arg_utils import EngineArgs

    parser = FlexibleArgumentParser(prog="vllm")
    serve = ServeSubcommand()
    serve.subparser_init(parser.add_subparsers(dest="subparser", required=True))
    ns = parser.parse_args(argv)
    serve.validate(ns)
    if ns.model_tag is not None:
        ns.model = ns.model_tag
    return EngineArgs.from_cli_args(ns)


def logical_config(engine, args):
    tp, dp = engine.tensor_parallel_size, engine.data_parallel_size
    additional = engine.additional_config or {}
    if not isinstance(additional, dict):
        raise ValueError("Expected a JSON object for --additional-config")
    for key in ("enable_force_eplb", "enable_flashcomm1"):
        if type(additional.get(key, False)) is not bool:
            raise ValueError(f"{key} must be a boolean")
    rank = args.rank if args.rank is not None else engine.data_parallel_rank
    return dict(tp=tp, dp=dp, ep=tp*dp if engine.enable_expert_parallel else 1,
                rank=rank if rank is not None else (engine.data_parallel_start_rank or 0),
                tp_rank=args.tp_rank or 0, pp=engine.pipeline_parallel_size,
                pp_rank=args.pp_rank or 0, cp=engine.decode_context_parallel_size,
                sp=tp if additional.get("enable_flashcomm1") else 1,
                enable_force_eplb=additional.get("enable_force_eplb", False))


def engine_from_directory(args):
    """Only specify trace inputs. Leave model and backend defaults to vLLM."""
    from vllm.engine.arg_utils import EngineArgs

    parallel = args.parallel
    options = {}
    # For TP+DP MoE, vLLM's default backend enables SP. Respect explicit SP=1.
    if parallel.ep > 1 and parallel.tp > 1 and parallel.dp > 1 and parallel.sp == 1:
        options["all2all_backend"] = "flashinfer_all2allv"
    engine = EngineArgs(
        model=str(args.model.resolve()), enforce_eager=True,
        tensor_parallel_size=parallel.tp, pipeline_parallel_size=parallel.pp,
        decode_context_parallel_size=parallel.cp, enable_expert_parallel=parallel.ep > 1,
        additional_config={"enable_flashcomm1": parallel.sp > 1,
                           "enable_force_eplb": args.enable_force_eplb},
        **options)
    return single_device(engine, args)


def single_device(engine, args):
    """Keep the parsed EngineArgs, changing only the single-worker capture settings."""
    length = args.context + args.query_len
    for key, required in (("max_model_len", length), ("max_num_seqs", args.tokens),
                          ("max_num_batched_tokens", args.scheduled)):
        limit = getattr(engine, key)
        if limit is not None and limit > 0 and limit < required:
            raise ValueError(f"{key}={limit} cannot fit this single step ({required})")
    for key in ("speculative_config", "kv_transfer_config", "enable_eplb",
                "async_scheduling", "num_gpu_blocks_override"):
        if getattr(engine, key, None):
            raise ValueError(f"{key} is unsupported by single-step capture")
    if getattr(engine, "prefill_context_parallel_size", 1) != 1:
        raise ValueError("Prefill context parallelism is unsupported")
    overrides = dict(model=str(args.model.resolve()), load_format="dummy",
                     skip_tokenizer_init=True, language_model_only=True,
                     data_parallel_size=1, data_parallel_rank=None, data_parallel_size_local=None,
                     data_parallel_start_rank=None, data_parallel_address=None, data_parallel_rpc_port=None,
                     data_parallel_external_lb=False, data_parallel_hybrid_lb=False,
                     distributed_executor_backend=None, nnodes=1, node_rank=0)
    if (engine.additional_config or {}).get("enable_deepgemm_pod_w4a4"):
        if (args.phase, args.parallel.tp, args.parallel.dp, args.parallel.ep, args.parallel.rank) != ("prefill", 1, 8, 8, 0):
            raise ValueError("POD capture requires prefill TP1 DP8 EP8 rank 0")
        # Ascend validates the logical topology during configuration.
        overrides.update(data_parallel_size=8, data_parallel_size_local=8)
    if engine.max_model_len in (None, -1):
        overrides["max_model_len"] = max(512, length)
    if engine.max_num_seqs is None:
        overrides["max_num_seqs"] = args.tokens
    if engine.max_num_batched_tokens is None:
        overrides["max_num_batched_tokens"] = max(512, args.scheduled)
    changes = {}
    for name, value in overrides.items():
        if hasattr(engine, name) and getattr(engine, name) != value:
            changes[name] = args.model.name if name == "model" else value
            setattr(engine, name, value)
    if args.engine is not None:
        args.scenario["serve_overrides"] = changes
    print("vllm serve: single-device overrides", sorted(changes), flush=True)
    return engine
