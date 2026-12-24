"""Compare independent OP-Model launches to device tasks by graph identity."""
from collections import Counter, defaultdict
from decimal import Decimal
import hashlib
import json
from pathlib import Path

from model_trace.graph.profiler import device_index, signature


def compare(folder):
    def load(name):
        return json.loads((folder / name).read_text())

    graph, cases, replay = map(load, ("execution_graph.json", "cases.json", "replay_native.json"))
    graph_id = graph.get("graph_id") or hashlib.sha256((folder / "execution_graph.json").read_bytes()).hexdigest()
    if replay["graph_id"] != cases["graph_id"] or cases["graph_id"] != graph_id:
        raise ValueError("replay and cases come from different graphs")
    refs = {ref["node"]: c["case_id"] for c in cases["cases"] for ref in c["refs"]}
    results = {r["case_id"]: r for r in replay["results"]}
    measured = device_index(folder, "profile_device.csv")
    expected = defaultdict(list)
    for n in graph["device_graph"]["nodes"]:
        expected[n["operator_id"]].append(n["device"])
    # A native call may launch other dispatcher operators. Compare the
    # whole recorded entry interval, retaining individual operator ownership.
    if (folder / "dispatch.json").exists() and graph["device_graph"].get("timing_source") == "capture":
        from model_trace.graph.correlation import load_case
        scopes = defaultdict(list)
        for task in load_case(folder)["tasks"]:
            owner = task["scope"].get("MTEntry")
            if owner and task.get("device_row"):
                scopes[owner].append(task["device_row"])
        for owner, tasks in scopes.items():
            expected[owner] = sorted(tasks, key=lambda t: Decimal(t["start"]))
    rows = []
    for n in graph["runs"][0]["nodes"]:
        if n.get("origin") != "native" or n["kind"] != "call_function":
            continue
        key = refs.get(n["id"])
        result = results.get(key, {})
        original = expected[n["id"]]
        actual = []
        for t in result.get("device_tasks", ()):
            index = (t["physical_stream"], t["task_id"], Decimal(t["start"]), t["kernel"])
            if index in measured:
                actual.append(measured[index])
        exact = (bool(original) and len(actual) == len(result.get("device_tasks", ()))
                 and list(map(signature, original)) == list(map(signature, actual)))
        rows.append(dict(node=n["id"], layer=n.get("layer"), entry=n["op_context"]["entry"],
                         case_id=key, status=result.get("status", "missing"),
                         kernels=[r["name"] for r in original], replay=[r["name"] for r in actual],
                         device_match=exact, shape_visible=bool(original) and all(
                             r["input"] is not None and r["output"] is not None for r in original),
                         output_match=result.get("output_bytes_match"), writes=n["call"]["writes"],
                         deps=n["deps"]))
    summary = dict(calls=len(rows), cases=len({r["case_id"] for r in rows if r["case_id"]}),
                   statuses=dict(Counter(r["status"] for r in rows)),
                   device_matches=sum(r["device_match"] for r in rows),
                   shape_visible=sum(r["shape_visible"] for r in rows),
                   output_checked=sum(r["output_match"] is not None for r in rows),
                   output_matches=sum(r["output_match"] is True for r in rows))
    return dict(graph_id=graph_id, summary=summary, calls=rows)


if __name__ == "__main__":
    import sys
    root = Path(sys.argv[1])
    report = compare(root)
    (root / "native_check.json").write_text(json.dumps(report, indent=2))
    from model_trace.trace_view import build
    build(root)
    print(report["summary"])
