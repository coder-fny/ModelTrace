"""Join an isolated OP-Model replay report to one captured device view."""
from collections import Counter
import json
from pathlib import Path
import sys

from examples._trace import compact_events


def coverage(folder):
    def read(name):
        return json.loads((folder / name).read_text())

    cases = read("cases.json")
    report = read("replay.json")
    run, = read("execution_graph.json")["runs"]
    if report["graph_id"] != cases["graph_id"] or report["device"] != "npu":
        raise ValueError("wrong graph or device")
    results = {r["case_id"]: r for r in report["results"]}
    if len(results) != len(cases["cases"]) or len(results) != len(report["results"]):
        raise ValueError("expected exactly one replay result per case")
    by_node = {}
    for case in cases["cases"]:
        row = results[case["case_id"]]
        if row["op"] != case["spec"]["op"]:
            raise ValueError("operator mismatch")
        for ref in case["refs"]:
            by_node[ref["node"]] = row
    by_dispatch = {n["dispatch_id"]: by_node[n["id"]] for n in run["nodes"]
                   if "dispatch_id" in n}
    counts, unique, by_op = Counter(), {}, {}
    for event in compact_events(folder):
        if event["tid"] != 3 or event["ph"] != "X":
            continue
        args = event["args"]
        if args.get("graph_node"):
            row = by_node[args["graph_node"]]
        elif args.get("dispatch_id") is None:
            counts["unlinked"] += 1
            continue
        else:
            row = by_dispatch[args["dispatch_id"]]
        if args["operator"] != row["op"]:
            raise ValueError("device dispatch mismatch")
        counts[row["status"]] += 1
        unique[row["case_id"]] = row
    for row in unique.values():
        by_op.setdefault(row["op"], Counter())[row["status"]] += 1
    return dict(device_steps=counts, linked_cases=Counter(r["status"] for r in unique.values()),
                by_operator=by_op)


if __name__ == "__main__":
    for directory in map(Path, sys.argv[1:]):
        result = coverage(directory)
        (directory / "coverage.json").write_text(json.dumps(result, indent=2))
        print(directory, result["device_steps"], result["linked_cases"])
