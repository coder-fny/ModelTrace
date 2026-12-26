"""Config-driven single-device Ascend forward."""
import argparse
import json
import os
import tempfile
import shutil
from pathlib import Path
from model_trace.parallel.runtime import Parallel
from model_trace.artifacts import execution_graph, output_dir, publish


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", type=Path)
    source.add_argument("--serve-command", help="Literal vllm serve command")
    source.add_argument("--serve-file", type=Path, help="File containing one vllm serve command")
    p.add_argument("--parallel", type=Path)
    p.add_argument("--rank", type=int, help="Logical DP rank for serve input")
    p.add_argument("--tp-rank", type=int)
    p.add_argument("--pp-rank", type=int)
    p.add_argument("--output", type=Path, default=Path("outputs/native"), help="New or empty capture directory")
    p.add_argument("--artifacts", type=Path, help="Low-level workspace for raw profiler and audit tools only")
    p.add_argument("--tokens", "--batch-size", type=int, default=4, help="Number of requests")
    p.add_argument("--phase", choices=("prefill", "decode"), default="decode")
    p.add_argument("--context", type=int, help="Computed history per decode request (default 129)")
    p.add_argument("--prompt-len", type=int, help="Tokens per fresh prefill request (default 128)")
    p.add_argument("--pp-input", type=Path, help="Read previous stage intermediate tensors (safetensors)")
    p.add_argument("--pp-output", type=Path, help="Save intermediate tensors for the next stage")
    p.add_argument("--native-plan", type=Path, help="Capture native arguments and tensor metadata for discovered functions")
    p.add_argument("--snapshot-native", action="store_true", help="Explicitly save full native tensors for byte comparisons")
    p.add_argument("--shapes-only", action="store_true", help="Record metadata without tensor snapshots")
    p.add_argument("--discover-native", action="store_true", help="Profile native Python launch scopes")
    p.add_argument("--capture-controls", action="store_true",
                   help="Save integer and bool control inputs for replay (may contain token IDs)")
    p.add_argument("--control-limit-mib", type=int, help="Maximum MiB per control tensor (default 4)")
    p.add_argument("--control-budget-mib", type=int, help="Maximum MiB of controls per capture (default 512)")
    p.add_argument("--series", action="store_true", help="Run independent profiles on one initialized worker")
    p.add_argument("--audit", choices=("off", "on"), help="Profiler baseline or instrumented acceptance run")
    view = p.add_mutually_exclusive_group()
    view.add_argument("--streams", dest="view", action="store_const", const="streams",
                      help="Show only measured concurrent kernel lanes")
    view.add_argument("--compact", dest="view", action="store_const", const="compact",
                      help="Show logical device tasks in one row")
    args = p.parse_args()
    if args.snapshot_native and (args.shapes_only or not args.native_plan):
        p.error("--snapshot-native requires --native-plan without --shapes-only")
    if args.shapes_only and args.capture_controls:
        p.error("--shapes-only excludes control snapshots")
    for limit in (args.control_limit_mib, args.control_budget_mib):
        if limit is not None and (not args.capture_controls or limit < 1):
            p.error("Control limits require --capture-controls and positive MiB values")
    if args.view and args.audit == "off":
        p.error("The baseline has no annotated lanes")
    if args.audit and not args.artifacts:
        p.error("--audit requires --artifacts")
    if args.native_plan and (not args.artifacts or args.audit or args.discover_native):
        p.error("--native-plan requires --artifacts and a separate non-audit capture")
    if args.audit and args.capture_controls:
        p.error("audit excludes control snapshots because they add copy kernels")
    if args.series:
        if (not args.artifacts or args.audit or args.native_plan or args.discover_native
                or args.capture_controls or args.pp_output or args.view or args.phase != "prefill"):
            p.error("--series requires fresh prefill artifacts and manages capture modes internally")
        args.shapes_only = True
    target = args.output
    if not args.artifacts:
        try:
            target = output_dir(target)
        except ValueError as exc:
            p.error(str(exc))
    elif not args.series:
        if target == p.get_default("output"):
            target = args.artifacts / "trace_view.json"
        if target.suffix != ".json" or target.exists():
            p.error("Choose an unused .json output path")
    with tempfile.TemporaryDirectory() as temp:
        args.output = args.artifacts or Path(temp, "capture")
        # The serve parser imports platform plugins that register composite ops.
        from model_trace.engine.runner import observe_registrations
        with observe_registrations(args):
            capture(args, p)
        if args.series:
            return
        # Select the requested view even when the target is inside the capture directory.
        filename = {"compact": "trace_compact.json", "streams": "trace_streams.json"}.get(
            args.view, "trace_view.json")
        source = args.output / ("trace.json" if args.audit == "off" else filename)
        if not args.artifacts:
            graph = execution_graph(args.output) if args.capture_controls else args.output / "execution_graph.json"
            publish(target, source, graph)
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.resolve() != target.resolve():
            shutil.copyfile(source, target)
        print(target)


def capture(args, p):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    args.engine = None
    if args.model is not None:
        if args.parallel is None or any(r is not None for r in (args.rank, args.tp_rank, args.pp_rank)):
            p.error("--model requires --parallel with ranks in the JSON")
        raw = json.loads(args.parallel.read_text())
    else:
        if args.parallel is not None:
            p.error("Serve input already defines parallel settings")
        from model_trace.engine.serve import parse_engine, logical_config
        try:
            args.engine = parse_engine(args.serve_file.read_text() if args.serve_file else args.serve_command)
            raw = logical_config(args.engine, args)
        except ValueError as exc:
            p.error(str(exc))
        args.model = Path(args.engine.model)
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
    if not 1 <= args.tokens <= 64 or args.context < 0:
        p.error("Invalid request dimensions")
    args.model = path.parent
    args.scenario = args.parallel.scenario(args.scheduled, args.context)
    args.scenario.update(tokens=args.tokens, global_batch=args.tokens * args.parallel.dp,
                         phase=args.phase, query_len=args.query_len, scheduled_tokens=args.scheduled,
                         enable_force_eplb=args.enable_force_eplb)
    if args.engine is not None:
        from model_trace.engine.serve import single_device
        try:
            single_device(args.engine, args)
        except ValueError as exc:
            p.error(str(exc))
    from model_trace.engine.runner import run
    run(args)


if __name__ == "__main__":
    main()
