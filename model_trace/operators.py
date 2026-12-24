"""CPU operator trace export and comparison with ModelTrace Actual Operators."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

def dependencies(calls, order):
    # FX deps already include prior writers, including tuple-valued edges.
    for node in calls:
        if node["id"] in order:
            for src in dict.fromkeys(node["deps"]):
                if src in order:
                    yield src, node["id"]


def cpu_trace(graph):
    events = []
    flow = 0
    for pid, run in enumerate(graph["runs"], 1):
        title = f"CPU · {graph.get('model', '')} · {graph.get('phase', '')} · {run['tokens']} tokens · EP{run['ep']}"
        events.append(dict(ph="M", pid=pid, tid=0, name="process_name", args=dict(name=title)))
        for tid, name in enumerate(["Layers", "Modules", "Operators"], 1):
            events.append(dict(ph="M", pid=pid, tid=tid, name="thread_name", args=dict(name=name)))
        calls = [n for n in run["nodes"] if n["kind"] == "call_function"]
        # FakeTensor queries its device while dispatching. Keep these in the
        # diagnostic graph, but omit them from the tensor computation track.
        order = {n["id"]: i for i, n in enumerate(n for n in calls if n["op"] != "prim.device.default")}
        parents, children = defaultdict(list), defaultdict(list)
        for src, dst in dependencies(calls, order):
            parents[dst].append(src)
            children[src].append(dst)
            flow += 1
            for ph, ts in (("s", 10*order[src]+8), ("f", 10*order[dst]+1)):
                events.append(dict(ph=ph, ts=ts, pid=pid, tid=3, name="tensor", cat="dataflow",
                                   id=flow, **({"bp": "e"} if ph == "f" else {})))
        spans = {}
        for node in calls:
            key = node["id"]
            if key not in order:
                continue
            ts = 10*order[key]
            layer = f"Layer {node['layer']}" if node.get("layer") is not None else node.get("scope_label", "Unassigned")
            module = node.get("module") or "Model"
            for tid, cat, name in ((1, "Layer", layer), (2, "Module", module)):
                if tid not in spans or spans[tid]["name"] != name or spans[tid]["args"]["layer"] != layer:
                    spans[tid] = dict(ph="X", pid=pid, tid=tid, ts=ts, dur=0, cat=cat, name=name,
                                      args=dict(layer=layer))
                    events.append(spans[tid])
                spans[tid]["dur"] += 10
            args = dict(operator=node["op"], graph_node=key, case_index=pid, layer=layer,
                        module=module, origin=node["origin"], phase=graph.get("phase"),
                        tensor_inputs=node["inputs"], tensor_outputs=node["output"],
                        producers=parents[key], consumers=children[key])
            events.append(dict(ph="X", ts=ts, dur=9, pid=pid, tid=3, cat="Operator",
                               name=node["op"], args=args))
    return dict(traceEvents=events, timing="CPU operator order only. No device timing or kernels.")


def operator_rows(trace):
    # A single operator can span several kernel slots and overlap another
    # operator. Count each graph node once in order of first appearance.
    rows = {}
    for e in sorted(trace["traceEvents"], key=lambda e: (e["pid"], e.get("ts", 0))):
        if e["ph"] != "X" or e.get("cat") != "Operator" or ("views" in trace and e["pid"] != 1):
            continue
        args = e["args"]
        for op in args.get("concurrent", [args]):
            case = op.get("case_index", args.get("case_index", e["pid"]))
            rows.setdefault((case, op["graph_node"]), op)
    return rows


def signatures(trace):
    rows = operator_rows(trace)
    index = {k: i for i, k in enumerate(rows)}
    def tensor(t):
        if isinstance(t, (list, tuple)):
            return [tensor(x) for x in t]
        if t is None:
            return None
        if not isinstance(t, dict) or "shape" not in t or "dtype" not in t:
            raise ValueError("Incomplete tensor metadata")
        return [t["shape"], t["dtype"]]
    return [dict(case=case, operator=o["operator"],
                 inputs=[tensor(x["tensor"]) for x in o["tensor_inputs"]],
                 outputs=tensor(o["tensor_outputs"]),
                 producers=sorted(index[case, k] for k in o["producers"]))
            for (case, _), o in rows.items()]


def compare(reference, candidate):
    from itertools import zip_longest
    left, right = signatures(reference), signatures(candidate)
    if not left or not right:
        raise ValueError("Both traces must contain captured Operators")
    differences = [dict(index=i, reference=a, candidate=b)
                   for i, (a, b) in enumerate(zip_longest(left, right)) if a != b]
    return dict(match=not differences, reference_calls=len(left), candidate_calls=len(right),
                differing_positions=len(differences), first_difference=next(iter(differences), None))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    result = compare(json.loads(args.reference.read_bytes()), json.loads(args.candidate.read_bytes()))
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["match"] else 1)
