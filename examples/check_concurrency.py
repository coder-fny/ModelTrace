"""Independently verify all interval overlaps and OP-Model scheduling references."""
import argparse
import csv
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path


def overlaps(intervals):
    active, pairs, peak = {}, set(), 0
    for start, stop, key in sorted(intervals):
        assert stop > start
        active = {k: v for k, v in active.items() if v > start}
        pairs.update(tuple(sorted((k, key))) for k in active)
        active[key] = stop
        peak = max(peak, len(active))
    return pairs, peak


def check(folder, baseline=None):
    def read(name):
        return json.loads((folder / name).read_text())

    manifest = read("cases.json")
    schedule = manifest["device_schedule"]
    ref = {ref["node"]: case["case_id"] for case in manifest["cases"] for ref in case["refs"]}
    nodes = {n["kernel_id"]: n for n in schedule["kernels"]}
    trace = read("trace_streams.json")["traceEvents"]
    cells = [e for e in trace if e["ph"] == "X" and e["tid"] >= 4]
    assert all(e["ph"] in ("M", "X") for e in trace)
    physical, logical, lanes = [], [], Counter()
    measured = {}
    source = folder if schedule["timing_source"] == "capture" else baseline
    if source is None:
        raise ValueError("Supply the original baseline for a baseline-timed view")
    with (source / "kernel_details.csv").open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            start = Decimal(r["Start Time(us)"])
            key = (int(r["Stream ID"]), int(r["Task ID"]), start, r["Name"])
            assert key not in measured
            measured[key] = (start, start + Decimal(r["Duration(us)"]))
    seen = set()
    for e in cells:
        a = e["args"]
        ident = a["device_node"]
        assert ident not in seen
        seen.add(ident)
        n = nodes[ident]
        assert (e["tid"]-4, e["ts"], e["dur"]) == (n["lane"], n["step"], n["width"])
        assert a["case_id"] == ref[a["graph_node"]] == n["case_id"]
        assert a["graph_node"] == n["operator_id"] and a["kernel"] == n["name"]
        d = a["device"]
        start, stop = measured.pop((n["stream"], d["task"], Decimal(d["start"]), n["name"]))
        physical.append((start, stop, ident))
        logical.append((e["ts"], e["ts"] + e["dur"], ident))
        lanes[ident] = e["tid"] - 4
    # The capture CSV also contains MTControl copies, explicitly excluded by
    # trace_view.load_case. Validate the complete retained task list below.
    if schedule["timing_source"] == "baseline":
        assert not measured
    assert len(nodes) == len(cells)
    actual, peak = overlaps(physical)
    drawn, height = overlaps(logical)
    assert peak == height == schedule["peak_concurrency"] == len(set(lanes.values()))
    assert all(lanes[a] != lanes[b] for a, b in drawn)
    # The annotated capture can have a different schedule from the uninstrumented baseline.
    # Compare by stream-local ordinal, never by the unsteady order between streams.
    from model_trace.device_graph import build_graph
    from model_trace.graph.correlation import load_case
    case = load_case(folder)
    annotated = build_graph(case)
    assert {n["id"] for n in annotated["nodes"]} == seen
    observed, observed_peak = overlaps([
        (Decimal(n["start"]), Decimal(n["start"]) + Decimal(n["duration_us"]), n["id"])
        for n in annotated["nodes"]])
    if schedule["timing_source"] == "capture":
        assert actual == observed
    if baseline is not None:
        # Align only for evaluation. Never write reference timestamps to the capture.
        reference = build_graph(case, baseline)
        expected, reference_peak = overlaps([
            (Decimal(n["start"]), Decimal(n["start"]) + Decimal(n["duration_us"]), n["id"])
            for n in reference["nodes"]])
    else:
        expected = reference_peak = None
    summary = dict(kernels=len(cells), excluded_snapshot_kernels=len(measured), physical_streams=sorted({n["stream"] for n in nodes.values()}),
                   kernel_lanes=height, peak=peak, overlaps=len(actual),
                   missing=sorted(actual-drawn), extra=sorted(drawn-actual),
                   simulated_local_tasks=sum(n["simulated"] for n in nodes.values()),
                   case_links=len(cells), source=schedule["timing_source"],
                   annotated_capture=dict(peak=observed_peak, overlaps=len(observed)))
    if expected is not None:
        summary["reference"] = dict(peak=reference_peak, overlaps=len(expected))
        summary["annotated_capture"].update(shared_with_reference=len(observed & expected),
                                           only_reference=sorted(expected - observed),
                                           only_capture=sorted(observed - expected),
                                           identical=observed == expected)
    print(folder, summary)
    (folder / "concurrency.json").write_text(json.dumps(summary, indent=2))
    assert actual == drawn


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("baseline", type=Path, nargs="?")
    args = parser.parse_args()
    check(args.folder, args.baseline)
