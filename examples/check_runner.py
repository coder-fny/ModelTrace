"""Cross-check an Ascend worker capture against OP-Model v2 and Chrome."""
import json
import sys
from collections import Counter
from pathlib import Path

from examples._trace import compact_events


def check(directory):
    def read(name):
        return json.loads((directory / name).read_text())

    graph = read("execution_graph.json")
    cases = read("cases.json")
    run, = graph["runs"]
    resources = read("kv_metadata.json")
    expected = [run.get("local_context", run["context"]) + run.get("query_len", 1)] * run["tokens"]
    assert resources and all(r["seq_lens"] == expected for r in resources.values())
    for name, resource in resources.items():
        if "phase" in run and "num_decodes" in resource and "num_prefills" in resource:
            assert resource["num_decodes"] == (run["tokens"] if run["phase"] == "decode" else 0)
            assert resource["num_prefills"] == (run["tokens"] if run["phase"] == "prefill" else 0)
        # Circular compressor state has no per-token slots.
        if "dcp" in run:
            assert resource["positions"] == [run["context"]] * run["tokens"]
            assert resource["local_kv_lens"] == run["dcp"]["local_kv_lens"]
            for slot, length, history in zip(resource["slot_mapping"], resource["local_kv_lens"],
                                             resource["local_history_lens"], strict=True):
                assert (slot >= 0 and length == history + 1) or (slot == -1 and length == history)
        elif resource.get("cache_kind") == "recurrent":
            assert len(resource["state_indices"]) == run["tokens"]
        elif not name.endswith(".compressor.state_cache"):
            slots = resource["slot_mapping"]
            assert len(slots) == run.get("scheduled_tokens", run["tokens"])
            if run.get("cp", 1) == 1:
                for slot in slots:
                    # Compressed caches can leave a complete slot unassigned.
                    if isinstance(slot, list):
                        assert slot and (min(slot) >= 0 or all(v == -1 for v in slot)), name
                    else:
                        assert slot >= 0, name
    assert graph["runner"] == "NPUModelRunner"
    assert graph["metadata_builders"] and graph["cache_blocks"] > 0
    assert cases["version"] == 2 and not cases["summary"]["rejected"]
    refs = {}
    for case in cases["cases"]:
        for ref in case["refs"]:
            assert ref["node"] not in refs and ref["run"] == 0
            refs[ref["node"]] = case["spec"]["op"]
    known = set()
    calls = {}
    for n in run["nodes"]:
        assert n["id"] not in known and set(n["deps"]) <= known
        known.add(n["id"])
        if n["kind"] == "call_function":
            calls[n["id"]] = n["op"]
    assert refs == calls
    depth = graph["model_config"]["num_hidden_layers"]
    start, end = run.get("layer_range", (0, depth))
    events = compact_events(directory)
    ops = [e for e in events if e["ph"] == "X" and e["tid"] == 3]
    launches = {n["launch_id"]: n for n in run["nodes"] if n.get("origin") == "triton"
                and n["kind"] == "call_function"}
    if launches:
        seen = set()
        for event in ops:
            info = event["args"]
            if info.get("stack_source") != "triton":
                continue
            node = launches[info["launch_id"]]
            seen.add(node["launch_id"])
            assert node["op"] == info["operator"] and node["id"] == info["graph_node"]
            assert node["op_context"]["grid"] == info["grid"] and info["python_stack"]
            assert info["scope"]["MTTriton"] == node["op_context"]["kernel"]
        assert seen == set(launches), set(launches) - seen
    assert ops and all(e["dur"] == 1 and e["ts"] == i for i, e in enumerate(ops))
    simulated = {n["dispatch_id"]: n for n in run["nodes"]
                 if n.get("op_context", {}).get("collective")}
    if simulated:
        visible = [e for e in ops if e["args"].get("simulation_kernels")]
        assert Counter(e["args"]["dispatch_id"] for e in visible) == Counter(simulated.keys())
        proxy = {ref["node"] for case in cases["cases"] if case["fidelity"] == "proxy"
                 for ref in case["refs"]}
        for e in visible:
            a = e["args"]
            node = simulated[a["dispatch_id"]]
            assert node["id"] in proxy and node["op"] == a["operator"]
            assert a["simulated"] and node["op_context"]["collective"] in e["name"]
            assert "kernel" not in a and a["python_stack"]
        for e in ops:
            if e["cat"] == "NPU fusion":
                assert e["args"]["fusion"] == e["args"]["operator"]
                assert e["args"]["kernel"] and not e["args"].get("simulated")
    for track in (1, 2):
        spans = [e for e in events if e["ph"] == "X" and e["tid"] == track]
        assert sum(e["dur"] for e in spans) == len(ops)
    assert {f"Layer {i}" for i in range(start, end)} <= {e["args"]["layer"] for e in ops}
    if "dcp" in run:
        assert not cases["summary"]["statuses"].get("needs_metadata")
        assert len(run["dcp"]["exchange_shapes"]) == end - start
        assert "AscendMlaDCPMetadataBuilder" in graph["metadata_builders"]
        for i in range(start, end):
            layer = [n for n in run["nodes"] if n.get("layer") == i]
            fia, = [n for n in layer if n["op"] == "npu.npu_fused_infer_attention_score_v2.default"]
            assert fia["call"]["kwargs"]["return_softmax_lse"] is True
            assert fia["op_context"]["kv_lens"] == run["dcp"]["local_kv_lens"]
            merged, = [n for n in layer if n["op"] == "vllm.dcp_a2a_fused.default"]
            assert merged["op_context"]["group"] == "dcp"
            assert merged["inputs"][0]["tensor"]["shape"][1] == merged["output"]["shape"][1] * run["cp"]
            tasks = [e["args"] for e in ops if e["args"]["layer"] == f"Layer {i}"]
            assert any(t.get("communication") == "Simulated DCP AllToAll" for t in tasks)
            assert any("merge" in t.get("kernel", "") and "dcp" in t["python_stack"] for t in tasks)
    for event in ops:
        info = event["args"]
        scope = info.get("scope") or {}
        if scope.get("MTLayer") and info.get("stack_source") == "triton":
            assert scope["MTLayer"] == info["layer"]
    print(graph["metadata_builders"], end - start, "layers,", len(ops), "tasks,", cases["summary"])


if __name__ == "__main__":
    check(Path(sys.argv[1]))
