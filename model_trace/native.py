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
    path = args.model / "config.json" if args.model.is_dir() else args.model
    cfg = json.loads(path.read_text())
    c = cfg.get("text_config", cfg)
    if not 1 <= args.tokens <= min(64,c["vocab_size"]) or not 0 <= args.context < c.get("max_position_embeddings", 2048):
        p.error("Invalid decode dimensions")
    os.environ.setdefault("HF_HUB_OFFLINE","1")
    if "compress_ratios" in c and "hc_mult" in c:
        from model_trace.flash_ascend import replay
        args.sparse, args.depth = True, c["num_hidden_layers"]
        if not 1 <= args.context <= 2047 or args.context % 2 == 0:
            p.error("Flash C2 replay requires an odd context in 1..2047")
        replay(args, c, [args.tokens], direct=True)
        return
    if path.name != "config.json":
        p.error("Expected a Hugging Face model directory or config.json")
    args.model = path.parent
    args.moe = cfg["architectures"][0] == "Qwen3MoeForCausalLM" and args.parallel.ep > 1
    args.scenario = args.parallel.scenario(args.tokens, args.context,
        c["num_experts"] if args.moe else 0, c["num_experts_per_tok"] if args.moe else 0)
    from model_trace.ascend import export
    export(args)


if __name__ == "__main__":
    main()
