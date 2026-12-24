"""Verify the graph -> case -> isolated device launch chain for a phase."""
from collections import Counter
import json
from pathlib import Path
import sys
import re

from model_trace.recording.triton_ir import analyze


def check(folder):
    def read(name):
        return json.loads((folder / (name + ".json")).read_text())

    manifest = read("cases")
    report = read("replay_triton")
    if report["graph_id"] != manifest["graph_id"] or report["device"] != "npu":
        raise ValueError("Mismatched replay report")
    cases = {c["case_id"]: c for c in manifest["cases"] if c["spec"]["op"].startswith("triton.")}
    results = report["results"]
    assert cases and len(results) == len(cases) and {r["case_id"] for r in results} == cases.keys()
    calls = Counter()
    graph_nodes = {n["id"]: n for n in read("execution_graph")["runs"][0]["nodes"]
                   if n.get("origin") == "triton" and "launch_id" in n}
    linked = {e["args"]["graph_node"] for e in read("trace_view")["traceEvents"]
              if "graph_node" in e.get("args", {})}
    assert linked == graph_nodes.keys()
    modules = read("triton_ir") if (folder / "triton_ir.json").exists() else {}
    flows = set()
    for row in results:
        case = cases[row["case_id"]]
        assert row["status"] == "passed" and not case["missing"], row
        assert row["device_kernel"] == case["spec"]["op"].split(".")[-1]
        assert row["flow_id"] not in flows and row["task_id"] is not None
        flows.add(row["flow_id"])
        for ref in case["refs"]:
            node = graph_nodes[ref["node"]]
            assert node["op"] == case["spec"]["op"] and node["call"]["writes"]
            ctx = node["op_context"]
            if modules or "ttir" in ctx:
                effects = ctx["ttir"]
                ir = modules[effects["sha256"]]
                assert effects == analyze(ir, tuple(ctx["parameters"]))
                assert not effects["errors"] and not node["missing"]
                assert effects == case["spec"]["context"]["ttir"]
                assert row["ttir_sha256"] == effects["sha256"]
                if "relocated_slots" in row:
                    plan = ctx.get("relocation", {"tables": {}, "regions": []})
                    assert plan == case["spec"]["context"].get("relocation", {"tables": {}, "regions": []})
                    indirect = {a["arg"] for a in effects["accesses"] if a["depth"]}
                    assert set(plan["tables"]) == indirect
                    assert row["relocated_slots"] == sum(map(len, plan["tables"].values()))
                    assert row["mapped_bytes"] == sum(r["size"] for r in plan["regions"])
                    for arg in indirect:
                        index = ctx["parameters"].index(arg)
                        edge = node["call"]["args"][index]["edge"]
                        assert "control_id" not in node["inputs"][edge]
                instructions = {i for i, line in enumerate(ir.splitlines(), 1)
                                if re.search(r"\btt\.(load|store|atomic_cas|atomic_rmw)\b", line)}
                assert instructions == {a["line"] for a in effects["accesses"]}
            calls[node["id"]] += 1
    assert calls == Counter(graph_nodes.keys())
    print(folder, len(calls), "launches,", len(cases), "cases,", len(flows), "verified device tasks")


if __name__ == "__main__":
    for folder in map(Path, sys.argv[1:]):
        check(folder)
