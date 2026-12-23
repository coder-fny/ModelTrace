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
    p.add_argument("--tokens", type=int, default=4)
    p.add_argument("--context", type=int, default=129)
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
    raw.setdefault("dp", raw.get("ep", 1))
    args.parallel = Parallel(**raw)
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
    if not 1 <= args.tokens <= min(64, c["vocab_size"]) or not 0 <= args.context < c.get("max_position_embeddings", 2048):
        p.error("Invalid decode dimensions")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    args.model = path.parent
    args.scenario = args.parallel.scenario(args.tokens, args.context,
        c.get("n_routed_experts", c.get("num_experts", 0)), c.get("num_experts_per_tok", 0))
    from model_trace.runner import run
    run(args)


if __name__ == "__main__":
    main()
