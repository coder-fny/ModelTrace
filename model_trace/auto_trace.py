"""Automatic local model discovery and auditable CPU shape tracing."""
import argparse
import html
import json
import traceback
import sys
from collections import Counter
from pathlib import Path


def diagnostic(stage, error):
    from model_trace.cpu.adaptation import describe, locate
    frames = traceback.extract_tb(error.__traceback__)
    source = next((f for f in reversed(frames) if "/vllm/" in f.filename), frames[-1])
    issue = dict(stage=stage, error=type(error).__name__, message=str(error) or source.line,
                source=f"{source.filename}:{source.lineno}", function=source.name,
                operator=str(getattr(error, "func", "") or "") or None,
                stack=traceback.format_exception(error)[-12:])
    failure = locate(error)
    if failure:
        issue["contract"] = describe(failure)
        issue["operator"] = issue["contract"]["operator"]
    return issue


def discover(args, issues):
    from model_trace.trace import run
    config = args.model / "config.json"
    raw = json.loads(config.read_text(encoding="utf-8"))
    args.requested = raw.get("architectures", [])
    text = raw.get("text_config", raw)
    if not 0 <= args.context < text.get("max_position_embeddings", 2**31):
        raise ValueError("Invalid context")
    try:
        return run(args)
    except Exception as exc:
        if (args.strict or args.requested != ["DeepseekV41ForCausalLM"]
                or args.stage not in ("model_init", "ep_adapter")
                or not hasattr(args, "resolved")):
            raise
        issues.append(diagnostic(args.stage, exc))
    args.stage = "partial_text_proxy"
    from model_trace.dsv41 import simulate
    cases = [(n, ep) for n in args.tokens for ep in args.ep]
    return simulate(config, cases, args.profile_out, args.timing, args.rank, args.context, graph=True)


def meta_status(op):
    import torch
    # Absence of a Meta kernel does not rule out composite decompositions.
    try:
        namespace, name, overload = op.split(".")
        dispatcher = getattr(getattr(getattr(torch.ops, namespace), name), overload)
        return dispatcher.has_kernel_for_dispatch_key("Meta")
    except (ValueError, AttributeError, RuntimeError):
        return None


def export(args, data, issues):
    def save(name, value):
        (args.output / name).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf8")

    import torch
    counts = Counter()
    lifetimes = []
    if data:
        for case, scenario in enumerate(data["runs"]):
            nodes = scenario["nodes"]
            last = {}
            for i, node in enumerate(nodes):
                if node["kind"] == "call_function":
                    counts[node["op"], node["origin"]] += 1
                for edge in node["inputs"]:
                    last[edge["id"]] = i
            for i, node in enumerate(nodes):
                if node["output"] is not None:
                    lifetimes.append(dict(case=case, id=node["id"], created=i,
                                          last_direct_use=last.get(node["id"], i), tensor=node["output"]))
        from model_trace.operators import cpu_trace
        save("execution_graph.json", data)
        save("trace_view.json", cpu_trace(data))
    operators = [dict(op=k, origin=o, calls=v, direct_meta=meta_status(k)) for (k, o), v in sorted(counts.items())]
    total = sum(counts.values())
    native = sum(v for (_, origin), v in counts.items() if origin == "cpu_fx")
    status = "blocked" if not data else "partial" if native != total or issues else "captured"
    report = dict(status=status, requested=getattr(args, "requested", []),
                  resolved=getattr(args, "resolved", None), backend="CPU FakeTensor",
                  mode=data["adaptation"] if data else None,
                  scope=data["scope"] if data else None,
                  captured_fx_calls=total, framework_calls=native, proxy_calls=total-native,
                  framework_share=round(native/total, 4) if total else None,
                  definition="Share of captured FX call_function nodes outside marked proxies. Not device coverage.",
                  runtime_rules=getattr(args, "runtime_rules", []),
                  blockers=issues)
    save("coverage.json", report)
    if issues:
        save("agent_task.json", dict(
            entry=str(Path(sys.argv[0]).resolve()), python=sys.executable,
            runtime_rules=report["runtime_rules"], torch=str(torch.__version__),
            max_adapt=args.max_adapt, rules=str(args.rules.resolve()) if args.rules else None,
            model=str(args.model.resolve()), requested=report["requested"],
            resolved=report["resolved"], tokens=args.tokens, context=args.context,
            ep=args.ep, rank=args.rank, strict=args.strict,
            kind="operator" if issues[-1]["operator"] else "runtime",
            issue=issues[-1], attempts=getattr(getattr(args, "adaptation", None), "history", [])))
    save("unsupported_ops.json", [e for e in issues if e["operator"]])
    save("operator_list.json", operators)
    save("tensor_lifecycle.json", lifetimes)
    esc = html.escape
    rows = "".join(f"<tr><td>{esc(op)}</td><td>{origin}</td><td>{n}</td></tr>"
                   for (op, origin), n in counts.most_common())
    message = "".join(f"<p>{esc(x['stage'])} · {esc(x['message'])} · {esc(x['source'])}</p>" for x in issues)
    links = '<a href="coverage.json">诊断记录</a>'
    if data:
        links += ' · <a href="trace.json">时间线</a> · <a href="execution_graph.json">执行图</a>'
    page = f"""<!doctype html><meta charset="utf-8"><title>ModelTrace | {status}</title>
    <style>body{{font:16px/1.7 system-ui;max-width:1050px;margin:4% auto;color:#153650}}
    table{{width:100%;text-align:left}}td,th{{padding:6px;border-bottom:1px solid #cee}}a{{color:teal}}</style>
    <h1>{esc(str(report['resolved'] or args.model.name))} · {status}</h1>{links}
    <p>{esc(str(report['scope'] or 'Forward 未完成'))}</p>{message}
    <h2>已捕获 FX 调用 {total} · 框架路径 {native} · 模拟路径 {total-native}</h2>
    <p>按 FX 调用次数统计，包含视图等操作。未执行分支不计入分母。此比例无法反映设备算子覆盖率。</p>
    <table><tr><th>操作</th><th>来源</th><th>调用次数</th></tr>{rows}</table>"""
    (args.output / "coverage_report.html").write_text(page, encoding="utf8")
    print(status, args.output, flush=True)


def main():
    if sys.argv[1:2] == ["demo"]:
        from model_trace.demo import main as demo
        return demo(sys.argv[2:])
    if sys.argv[1:2] == ["run"]:
        from model_trace.pipeline import main as run
        return run(sys.argv[2:])
    parser = argparse.ArgumentParser(
        prog="model-trace",
        description="ModelTrace | Explore inference operators, shapes and dependencies.",
        usage="%(prog)s {demo,run} ...  |  %(prog)s --model MODEL --output OUTPUT [options]",
        epilog="model-trace demo --help  •  generate a synthetic Trace View example\n"
               "model-trace run --help   •  Ascend Prefill / Decode and device verification\n"
               "model-trace --model ...  •  static CPU analysis with vLLM (options above)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokens", "--batch-size", type=int, nargs="+", default=[4])
    parser.add_argument("--ep", type=int, nargs="+", default=[1])
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--context", type=int, default=128)
    parser.add_argument("--strict", action="store_true", help="Disable partial DSV4.1 fallback")
    parser.add_argument("--rules", type=Path, help="Previously verified rule manifest")
    parser.add_argument("--max-adapt", type=int, default=4, help="Maximum new rules per run (0 disables)")
    args = parser.parse_args()
    if args.max_adapt < 0:
        parser.error("--max-adapt must be nonnegative")
    if min(args.tokens) < 1 or not 0 <= args.rank < min(args.ep):
        parser.error("Expected positive token counts and 0 <= rank < EP")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Choose a new or empty output directory")
    try:
        from model_trace.cpu.adaptation import Adaptation
        from model_trace import trace
        import vllm
    except ImportError as exc:
        parser.error(f"Tracing dependencies unavailable: {exc}. See README.md.")
    args.output.mkdir(parents=True, exist_ok=True)
    args.profile_out = args.output / "trace.json"
    args.timing = "static"
    args.stage = "rules"
    issues = []
    try:
        with Adaptation(args.output, args.max_adapt, args.rules) as args.adaptation:
            args.stage = "config_read"
            data = discover(args, issues)
    except Exception as exc:
        issues.append(diagnostic(args.stage, exc))
        export(args, None, issues)
        raise SystemExit(1)
    export(args, data, issues)


if __name__ == "__main__":
    main()
