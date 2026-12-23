"""Config-driven single-device Ascend forward."""
import argparse
import json
import os
import tempfile
import shutil
from pathlib import Path
from model_trace.runtime import Parallel


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--parallel", required=True, type=Path)
    p.add_argument("--output", type=Path, default=Path("trace_view.json"))
    p.add_argument("--artifacts", type=Path, help="Keep raw capture and execution_graph.json for OP-Model")
    p.add_argument("--tokens", "--batch-size", type=int, default=4, help="Number of requests")
    p.add_argument("--phase", choices=("prefill", "decode"), default="decode")
    p.add_argument("--context", type=int, help="Computed history per decode request (default 129)")
    p.add_argument("--prompt-len", type=int, help="Tokens per fresh prefill request (default 128)")
    p.add_argument("--pp-input", type=Path, help="Read previous stage intermediate tensors (safetensors)")
    p.add_argument("--pp-output", type=Path, help="Save intermediate tensors for the next stage")
    args = p.parse_args()
    target = args.output
    if target.suffix != ".json" or target.exists():
        p.error("Choose an unused .json output path")
    with tempfile.TemporaryDirectory() as temp:
        args.output = args.artifacts or Path(temp, "capture")
        capture(args, p)
        target.parent.mkdir(parents=True, exist_ok=True)
        source = args.output / "trace_view.json"
        if source.resolve() != target.resolve():
            shutil.copyfile(source, target)
        print(target)


def capture(args, p):
    raw = json.loads(args.parallel.read_text())
    args.enable_force_eplb = raw.pop("enable_force_eplb", False)
    if type(args.enable_force_eplb) is not bool:
        p.error("enable_force_eplb must be a JSON boolean")
    for alias in ("dcp", "dcp_rank"):
        if alias in raw:
            if alias[1:] in raw:
                p.error(f"Specify only one of {alias} and {alias[1:]}")
            raw[alias[1:]] = raw.pop(alias)
    if "dp" not in raw:
        raw["dp"] = max(1, raw.get("ep", 1) // max(1, raw.get("tp", 1)))
    if "cp_rank" not in raw and type(raw.get("cp")) is int and raw["cp"] > 1:
        raw["cp_rank"] = raw.get("tp_rank", 0) % raw["cp"]
    args.parallel = Parallel(**raw)
    if args.parallel.pp_rank and not args.pp_input:
        p.error("Non-first stages require --pp-input from the preceding stage")
    if args.pp_input and not args.parallel.pp_rank:
        p.error("First pipeline stage has no incoming tensors")
    if args.pp_output and (args.parallel.pp_rank == args.parallel.pp - 1 or args.pp_output.exists()):
        p.error("Choose a non-final pipeline stage and an unused PP output path")
    path = args.model / "config.json" if args.model.is_dir() else args.model
    if path.name != "config.json":
        p.error("Expected a Hugging Face directory or config.json")
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        p.error("Choose an empty artifacts directory")
    cfg = json.loads(path.read_text())
    c = cfg.get("text_config", cfg)
    if args.phase == "prefill":
        if args.context not in (None, 0):
            p.error("Fresh prefill has no computed history. Use --prompt-len")
        args.context = 0
        args.query_len = 128 if args.prompt_len is None else args.prompt_len
        if args.query_len < 2:
            p.error("Prefill needs at least two prompt tokens to distinguish it from decode")
    else:
        if args.prompt_len is not None:
            p.error("--prompt-len is only valid for prefill")
        args.context = 129 if args.context is None else args.context
        args.query_len = 1
    args.scheduled = args.tokens * args.query_len
    if not 1 <= args.tokens <= min(64, c["vocab_size"]) or not 0 <= args.context <= c.get("max_position_embeddings", 2048) - args.query_len:
        p.error("Invalid request dimensions")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    args.model = path.parent
    args.scenario = args.parallel.scenario(args.scheduled, args.context,
        c.get("n_routed_experts", c.get("num_experts", 0)), c.get("num_experts_per_tok", 0), native=True)
    args.scenario.update(tokens=args.tokens, global_batch=args.tokens * args.parallel.dp,
                         phase=args.phase, query_len=args.query_len, scheduled_tokens=args.scheduled,
                         enable_force_eplb=args.enable_force_eplb)
    from model_trace.runner import run
    run(args)


if __name__ == "__main__":
    main()
