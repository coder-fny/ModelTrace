"""Compare a captured phase to standalone device evidence, per invocation."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

from examples.check_replay import coverage

from examples._trace import compact_events


def check(folder):
    def read(name):
        return json.loads((folder / (name + ".json")).read_text())

    graph, manifest, report = map(read, ("execution_graph", "cases", "replay"))
    nodes = {n["id"]: n for n in graph["runs"][0]["nodes"]}
    dispatch = {n["dispatch_id"]: n["id"] for n in nodes.values() if "dispatch_id" in n}
    scopes = graph["composites"]
    for i, scope in enumerate(scopes):
        assert i == scope["id"] and (scope["parent"] is None or scope["parent"] < i)
        assert all(nodes[k]["composite_id"] == i for k in scope["children"])
    results = {row["case_id"]: row for row in report["results"]}
    by_node = {ref["node"]: results[c["case_id"]] for c in manifest["cases"] for ref in c["refs"]}
    counts = coverage(folder)
    expected = defaultdict(list)
    for event in compact_events(folder):
        if event["ph"] != "X" or event["tid"] != 3:
            continue
        args = event["args"]
        if args.get("simulated"):
            continue
        node = args.get("graph_node") or dispatch.get(args.get("dispatch_id"))
        if node is None:
            continue
        if "composite_id" in nodes[node]:
            assert args["composite_path"][-1] == scopes[nodes[node]["composite_id"]]["op"]
        expected[node].append(args["kernel"])
    mismatches = []
    for node, kernels in expected.items():
        row = by_node[node]
        actual = [task["kernel"] for task in row.get("device_tasks", [])]
        if actual != kernels:
            mismatches.append(dict(node=node, case_id=row["case_id"], op=row["op"],
                                   status=row["status"], expected=kernels, actual=actual))
    summary = dict(phase=graph["phase"], composites=Counter(c["op"] for c in scopes),
                   calls=len(by_node), cases=len(results), replay=report["summary"],
                   device_steps=counts["device_steps"], linked_cases=counts["linked_cases"],
                   device_calls=len(expected), matching_calls=len(expected)-len(mismatches))
    (folder / "discovery.json").write_text(json.dumps(dict(summary, mismatches=mismatches), indent=2))
    print(summary)


if __name__ == "__main__":
    for directory in map(Path, sys.argv[1:]):
        check(directory)
