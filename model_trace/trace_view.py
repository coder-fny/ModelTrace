"""Export one or more captured runs as Trace Views."""
import json
from pathlib import Path

from model_trace.graph.correlation import load_case
from model_trace.graph.device_shapes import device_case


def combine(directories, output, *, streams=False, flows=False, focus=None, kernel_gap=4, timeline=False, ideal=None, compact=False, linked=False, match_line=False):
    cases = [load_case(p) for p in directories]
    if linked or match_line:
        ideal = "compare"
    if (not any((ideal, compact, streams, flows, focus, timeline)) and Path(output).suffix == ".json"
            and all(c.get("runner") and c.get("flow_calls") and
                    any(t.get("device_row") for t in c["tasks"]) for c in cases)):
        ideal = "compare"
    if ideal:
        from model_trace.view.ideal import ideal_trace
        if ideal == "compare":
            from model_trace.view.compare import compare
            trace = compare(cases)
            if linked:
                from model_trace.view.linked import html, match_ids
                if Path(output).suffix == ".html":
                    Path(output).write_text(html(trace))
                    return cases
                match_ids(trace)
            if match_line:
                from model_trace.view.linked import match_lines
                match_lines(trace)
        else:
            trace = ideal_trace(cases, by_layer=ideal == "layers")
        Path(output).write_text(json.dumps(trace, ensure_ascii=False, allow_nan=False))
        return cases
    if flows or focus or timeline:
        from model_trace.view.chrome import multistream, profile
        from model_trace.view.dataflow import connect
        trace = multistream(cases) if streams else profile([device_case(c) for c in cases])
        if timeline:
            from model_trace.view.dataflow import timeline_html
            connect(trace, cases)
            Path(output).write_text(timeline_html(trace, cases, focus))
            return cases
        if Path(output).suffix == ".html":
            from model_trace.view.dataflow import explorer
            connect(trace, cases)
            Path(output).write_text(explorer(trace, cases, focus))
            return cases
        connect(trace, cases, focus)
        if streams:
            from model_trace.view.dataflow import space_lanes
            space_lanes(trace, kernel_gap)
        print(trace["dataflow"])
        Path(output).write_text(json.dumps(trace, ensure_ascii=False, allow_nan=False))
        return cases
    if streams:
        from model_trace.view.chrome import write_streams
        write_streams(output, cases)
        return cases
    if Path(output).suffix == ".json":
        from model_trace.view.chrome import write
        write(output, [device_case(c) for c in cases])
        return cases
    template = Path(__file__).with_name("trace_view.html").read_text(encoding="utf8")
    payload = json.dumps([device_case(c) for c in cases]).replace("<", r"\u003c")
    Path(output).write_text(template.replace("__TRACE_DATA__", payload), encoding="utf8")
    return cases


def build(directory, *, view="all"):
    """Export only the requested layout unless keeping a diagnostic workspace."""
    directory = Path(directory)
    data = load_case(directory)
    from model_trace.view.chrome import write
    if data.get("runner") and (directory / "execution_graph.json").exists():
        from model_trace.device_graph import attach
        from model_trace.view.chrome import write_streams
        data["device_graph"] = attach(directory, data)
        from model_trace.view.compare import compare
        if view in ("all", "compact"):
            write(directory / "trace_compact.json", [device_case(data)])
        if view in ("all", "streams"):
            write_streams(directory / "trace_streams.json", [data])
        if view in ("all", None):
            (directory / "trace_view.json").write_text(json.dumps(compare([data]), ensure_ascii=False, allow_nan=False))
    else:
        write(directory / "trace_view.json", [device_case(data)])


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    view = parser.add_mutually_exclusive_group()
    view.add_argument("--streams", action="store_true")
    view.add_argument("--compact", action="store_true")

    parser.add_argument("--flows", action="store_true", help="Add tensor flow arrows")
    parser.add_argument("--focus", help="Show only arrows incident to this operator ID")
    parser.add_argument("--kernel-gap", type=int, default=4, choices=range(21),
                        help="Spacer rows between kernel tracks in flow JSON (default 4)")
    parser.add_argument("--timeline", action="store_true", help="Interactive timeline HTML with adjustable spacing")
    view.add_argument("--match-line", action="store_true", help="Connect corresponding actual and ideal operators once")
    view.add_argument("--linked", action="store_true", help="Linked comparison JSON or interactive HTML")
    view.add_argument("--ideal", choices=("full", "layers", "compare"), help="Ideal operator dependency lanes")
    args = parser.parse_args()
    if args.match_line and (args.output.suffix != ".json" or args.timeline or args.focus or args.flows):
        parser.error("--match-line requires standalone JSON output")
    if args.linked and (args.output.suffix not in (".json", ".html") or args.timeline or args.focus or args.flows):
        parser.error("--linked requires standalone .json or .html output")
    if args.ideal and (args.output.suffix != ".json" or args.timeline or args.focus or args.streams):
        parser.error("--ideal requires JSON output and a separate view from --timeline/--focus/--streams")
    if args.timeline and args.output.suffix != ".html":
        parser.error("--timeline requires .html output")
    combine(args.directories, args.output, streams=args.streams or args.timeline, flows=args.flows,
            focus=args.focus, kernel_gap=args.kernel_gap, timeline=args.timeline, ideal=args.ideal, compact=args.compact, linked=args.linked, match_line=args.match_line)
