"""Cross-check an Ascend worker capture against OP-Model v2 and Chrome."""
import json
import sys
from collections import Counter
from pathlib import Path


def check(directory):
    def read(name):
        return json.loads((directory / name).read_text())

    graph = read("execution_graph.json")
    cases = read("cases.json")
    run, = graph["runs"]
    resources = read("kv_metadata.json")
    ratios = None
    if graph["model"] == "demo-dsv41":
        config = Path(__file__).resolve().parents[1] / "demo-dsv41" / "config.json"
        ratios = json.loads(config.read_text())["text_config"]["compress_ratios"]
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
            if ratios and name.endswith((".long_kv_cache", ".indexer.k_cache")):
                # Ascend compressed_slot_mapping writes only the last token
                # in each compression group. Other rows have no assigned slot.
                ratio = ratios[int(name.split(".layers.")[1].split(".")[0])]
                assert ratio > 0
                for i, slot in enumerate(slots):
                    position = run["context"] + i % run.get("query_len", 1)
                    if (position + 1) % ratio:
                        assert slot == [-1, -1], (name, i, slot)
                    else:
                        assert len(slot) == 2 and min(slot) >= 0, (name, i, slot)
            elif run.get("cp", 1) == 1:
                assert all(min(s) >= 0 if isinstance(s, list) else s >= 0 for s in slots), name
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
    events = read("trace_view.json")["traceEvents"]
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
    assert all(e["dur"] == 1 and e["ts"] == i for i, e in enumerate(ops))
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
    if graph["model"] == "demo-dsv41":
        assert run["ep"] == 64 and depth == 40
        indexer = [n["layer"] for n in run["nodes"]
                   if n["op"].endswith(".npu_quant_lightning_indexer_v3.default")]
        assert indexer == [2, 8, 14, 20, 24, 28, 32, 36], indexer
        if any("scope" in e["args"] for e in ops):
            layer_spans = [e["name"] for e in events if e.get("cat") == "Layer"
                           and e["name"].startswith("Layer ")]
            assert layer_spans == [f"Layer {i}" for i in range(start, end)]
            roles = {"_quantize_indexer_query_kernel": "Indexer",
                     "_prepare_indexer_indices_kernel": "Indexer",
                     "_pool_kernel": "Compressor",
                     "_cache_update_kernel": "Compressor"}
            hits = {name: [] for name in roles}
            for e in ops:
                a = e["args"]
                name = a.get("kernel")
                if name not in roles:
                    continue
                scope = a["scope"]
                assert scope["MTLayer"] == a["layer"]
                assert scope["MTModule"].endswith(".self_attn")
                assert scope["MTTriton"].endswith("." + name)
                assert a["module"] == roles[name]
                hits[name].append(a["layer"])
            for name, role in roles.items():
                expected = indexer if role == "Indexer" else [2, 8, 14]
                assert hits[name] == [f"Layer {i}" for i in expected], hits
        for op, count in (("npu_sparse_flash_mla", 1), ("npu_grouped_matmul", 2)):
            hits = Counter(n["layer"] for n in run["nodes"] if f".{op}." in n["op"])
            assert hits == Counter({i: count for i in range(start, end)}), hits
    print(graph["metadata_builders"], end - start, "layers,", len(ops), "tasks,", cases["summary"])


if __name__ == "__main__":
    check(Path(sys.argv[1]))
