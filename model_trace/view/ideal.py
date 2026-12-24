"""Logical operator lanes with unit cost and unlimited parallelism."""
from collections import defaultdict
from graphlib import TopologicalSorter

from model_trace.view.dataflow import project


def schedule(parents):
    """ASAP levels. Prefer continuing the longest remaining branch at forks."""
    order = list(TopologicalSorter(parents).static_order())
    depth, tail = {}, defaultdict(int)
    columns = defaultdict(list)
    for k in order:
        depth[k] = max((depth[p] + 1 for p in parents[k]), default=0)
        columns[depth[k]].append(k)
    for k in reversed(order):
        for p in parents[k]:
            tail[p] = max(tail[p], tail[k] + 1)

    lane = {}
    for step, keys in columns.items():
        keys.sort(key=lambda k: -tail[k])
        used = set()
        # Reserve continuations before assigning lanes to independent work.
        for k in keys:
            choices = [lane[p] for p in parents[k]
                       if depth[p] == step - 1 and lane[p] not in used]
            if choices:
                lane[k] = min(choices)
                used.add(lane[k])
        # A visually contiguous run must always be a real dependency chain.
        previous = {lane[k] for k in columns.get(step - 1, ())}
        free = (i for i in range(len(order)) if i not in used and i not in previous)
        for k in keys:
            if k not in lane:
                lane[k] = next(free)
    return depth, lane


def ideal_trace(cases, by_layer=False):
    from model_trace.view.chrome import multistream

    events, summaries = [], []
    flow_id = 0
    for case in cases:
        visible, operators = defaultdict(list), {}
        for e in multistream([case])["traceEvents"]:
            if e["ph"] != "X":
                continue
            if e["cat"] == "Operator":
                for op in e["args"].get("concurrent", [e["args"]]):
                    if op.get("graph_node"):
                        operators.setdefault(op["graph_node"], op)
            elif e["tid"] >= 4 and e["args"].get("graph_node"):
                visible[e["args"]["graph_node"]].append(e["args"])
        calls = {n["id"]: n for n in case["flow_calls"] if n["id"] in visible}
        if not calls or calls.keys() != visible.keys() or not calls.keys() <= operators.keys():
            raise ValueError("Ideal view requires an execution graph matching device calls")
        edges = project(case["flow_calls"], visible)
        incoming, outgoing, groups = defaultdict(list), defaultdict(list), {}
        for src, dst in edges:
            incoming[dst].append(src)
            outgoing[src].append(dst)
        for k in calls:
            label = operators[k]["layer"] if by_layer else "Full graph"
            groups.setdefault(label, []).append(k)
        phase = case["parallel"].get("phase", "")
        for label, keys in groups.items():
            pid = len(summaries) + 1
            local = set(keys)
            parents = {k: [p for p in incoming[k] if p in local] for k in keys}
            depth, lane = schedule(parents)
            width = max(lane.values()) + 1
            title = f'Ideal · {case["model"]} · {phase} · {label} · unit steps'
            events.append(dict(ph="M", pid=pid, tid=0, name="process_name", args=dict(name=title)))
            for i in range(width):
                events.append(dict(ph="M", pid=pid, tid=i+1, name="thread_name",
                                   args=dict(name=f"Operators {i+1}")))
                events.append(dict(ph="M", pid=pid, tid=i+1, name="thread_sort_index",
                                   args=dict(sort_index=i+1)))
            for k in sorted(keys, key=lambda k: (depth[k], lane[k])):
                cells = visible[k]
                # One slice per invocation. Preserve the Operator row's symbolic
                # and concrete shapes even when one call launches several kernels.
                args = dict(operators[k], ideal_step=depth[k], logical_lane=lane[k]+1,
                            producers=incoming[k], consumers=outgoing[k],
                            external_inputs=[p for p in incoming[k] if p not in local],
                            external_consumers=[p for p in outgoing[k] if p not in local],
                            kernels=[v["kernel"] for v in cells],
                            device_nodes=[v["device_node"] for v in cells],
                            physical_streams=list(dict.fromkeys(v["physical_stream"] for v in cells)),
                            simulated=any(v["simulated"] for v in cells))
                name = args["operator"]
                events.append(dict(ph="X", pid=pid, tid=lane[k]+1, cat="Operator",
                                   name=name, ts=depth[k]*10, dur=8, args=args))
            for dst in keys:
                for src in parents[dst]:
                    flow_id += 1
                    common = dict(pid=pid, id=flow_id, cat="DataFlow", name="Tensor flow",
                                  args=dict(source=src, target=dst, inputs=edges[src, dst]))
                    events.append(dict(common, ph="s", ts=depth[src]*10, tid=lane[src]+1))
                    events.append(dict(common, ph="f", ts=depth[dst]*10, tid=lane[dst]+1, bp="e"))
            summaries.append(dict(pid=pid, phase=phase, group=label, operators=len(keys),
                                  steps=max(depth.values())+1, lanes=width,
                                  arrows=sum(map(len, parents.values()))))
    return dict(traceEvents=events, ideal=summaries, by_layer=by_layer,
                assumptions="Unit cost, unlimited lanes, projected tensor dependencies only. "
                            "External inputs ready at step zero. Synthetic coordinates, no measured timing.")
