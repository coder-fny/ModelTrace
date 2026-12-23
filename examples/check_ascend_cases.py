"""Check the demo-qwen2 Ascend capture against OP-Model's cases.json."""
import argparse
import json
from pathlib import Path


def check(directory):
    def read(name):
        return json.loads((directory / name).read_text())

    graph = read("execution_graph.json")
    dispatch = read("dispatch.json")
    cases = read("cases.json")
    run, = graph["runs"]
    n = run["tokens"]
    assert graph["graph_version"] == 1 and graph["capture_method"] == "torch_dispatch"
    assert graph["reference_equal"] and all(graph["kv_nonzero"])
    assert graph["output_shape"] == [n, 256]
    assert cases["version"] == 2 and not cases["errors"]
    by_node = {}
    for case in cases["cases"]:
        assert not case["missing"] and case["fidelity"] == "specified", case
        for ref in case["refs"]:
            assert ref["run"] == 0 and ref["node"] not in by_node
            by_node[ref["node"]] = case["spec"]
    known = set()
    calls = []
    attention = []
    for node in run["nodes"]:
        assert set(node["deps"]) <= known and node["id"] not in known
        known.add(node["id"])
        if node["kind"] != "call_function":
            continue
        spec = by_node[node["id"]]
        assert spec["op"] == node["op"] == dispatch["nodes"][node["dispatch_id"]]["op"]
        calls.append(node)
        if node["op"] == "vllm.unified_attention_with_output.default":
            ctx = spec["context"]
            assert ctx["q_lens"] == [1]*n and ctx["kv_lens"] == [run["context"]+1]*n
            assert len(ctx["block_table"]) == n and len(ctx["slot_mapping"]) == n
            assert spec["args"][4] == node["module"]
            assert spec["writes"] == [spec["args"][3]["tensor"]] and spec["returns"] is None
            attention.append(node)
    assert len(calls) == len(dispatch["nodes"]) == len(by_node) == cases["summary"]["calls"]
    assert len(attention) == graph["model_config"]["num_hidden_layers"]
    for writer in attention:
        assert any(writer["id"] in node["deps"] for node in calls)
    tasks = [e for e in read("device_trace.json")["traceEvents"] if e["ph"] == "X"]
    assert tasks and all(t["cat"] == "NPU" for t in tasks)
    return dict(batch=n, device_tasks=len(tasks), **cases["summary"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    print(json.dumps([check(d) for d in parser.parse_args().directories], indent=2))
