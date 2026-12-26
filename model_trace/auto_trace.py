"""Automatic local model discovery and auditable CPU shape tracing."""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from model_trace.artifacts import output_dir, publish


def meta_status(op):
    from model_trace.cpu.registrations import resolve
    fn = resolve(op)
    return fn.has_kernel_for_dispatch_key("Meta") if fn is not None else None


def export(args, data):
    from model_trace.operators import cpu_trace
    calls = Counter(n["origin"] for run in data["runs"] for n in run["nodes"] if n["kind"] == "call_function")
    total = sum(calls.values())
    ops = {n["op"] for run in data["runs"] for n in run["nodes"] if n["kind"] == "call_function"}
    adaptation = getattr(args, "adaptation", None)
    data["coverage"] = dict(status="captured" if total == calls["cpu_fx"] else "partial",
                            calls=total, origins=dict(calls), direct_meta={op: meta_status(op) for op in sorted(ops)},
                            verified_rules=getattr(adaptation, "verified", {}))
    publish(args.output, cpu_trace(data), data)


def main():
    if sys.argv[1:2] == ["demo"]:
        from model_trace.demo import main as demo
        return demo(sys.argv[2:])
    if sys.argv[1:2] == ["run"]:
        from model_trace.pipeline import main as run
        return run(sys.argv[2:])
    parser = argparse.ArgumentParser(
        prog="model-trace",
        description="ModelTrace | Capture trace_view.json and execution_graph.json.",
        usage="%(prog)s {demo,run} ...  |  %(prog)s --model MODEL --output OUTPUT [options]",
        epilog="model-trace demo --help  •  generate a synthetic Trace View example\n"
               "model-trace run --help   •  Ascend Prefill / Decode and device verification\n"
               "model-trace --model ...  •  static CPU analysis with vLLM (options above)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--output", type=Path, required=True)
    from model_trace.cpu.registrations import add_options
    add_options(parser)
    parser.add_argument("--rules", type=Path, help="Previously verified rule manifest")
    parser.add_argument("--max-adapt", type=int, default=4, help="Maximum new rules per run (0 disables)")
    args = parser.parse_args()
    if args.max_adapt < 0:
        parser.error("--max-adapt must be nonnegative")
    if min(args.tokens) < 1 or not 0 <= args.rank < min(args.ep):
        parser.error("Expected positive token counts and 0 <= rank < EP")
    try:
        args.output = output_dir(args.output)
        from model_trace.cpu.adaptation import Adaptation
        from model_trace import trace
    except (ImportError, ValueError) as exc:
        parser.error(str(exc))
    args.stage = "rules"
    try:
        with Adaptation(limit=args.max_adapt, rules=args.rules) as args.adaptation:
            data = trace.run(args)
    except Exception as exc:
        print(f"CPU capture failed at {args.stage}: {exc}", file=sys.stderr)
        if getattr(args, "adaptation", None) and args.adaptation.history:
            print(json.dumps(args.adaptation.history, ensure_ascii=False), file=sys.stderr)
        raise SystemExit(1) from exc
    export(args, data)


if __name__ == "__main__":
    main()
