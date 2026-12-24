"""Lay out semantic tracks on the same compressed intervals as their kernels."""
from collections import Counter
import re


def layer_track(kernels, primary):
    """Show model progress, keeping background work out of the layer header."""
    end = max(k["ts"] + k["dur"] for k in kernels)
    transitions, main = {}, {}
    for k in kernels:
        a = k["args"]
        label = a["layer"]
        if label in ("Input", "NPU", "Output"):
            path = (a.get("scope") or {}).get("MTModule", "")
            match = re.search(r"(?:^|\.)layers\.(\d+)(?:\.|$)", path)
            if match:
                label = "Layer " + match[1]
        if label.startswith("Layer "):
            transitions.setdefault(label, k["ts"])
            if a.get("physical_stream") == primary:
                main.setdefault(label, k["ts"])
    transitions.update(main)
    if not transitions:
        return {"Full graph": (0, end)}
    starts = sorted((ts, name) for name, ts in transitions.items())
    # An earlier-starting background layer can overlap the previous layer.
    # Only the header is a progression; task details retain their own scope.
    if starts[0][0]:
        starts.insert(0, (0, "Input"))
    last = max((k["ts"] + k["dur"] for k in kernels if k["args"]["layer"].startswith("Layer ")), default=end)
    if starts[-1][0] < last < end and any(k["ts"] >= last and k["args"]["layer"] == "Output"
                          and k["args"].get("physical_stream") == primary for k in kernels):
        starts.append((last, "Output"))
    return {name: (start, stop) for (start, name), (stop, _) in zip(starts, starts[1:]+[(end, None)])
            if stop > start}


def split_tracks(events, peak):
    """Retain the exact flow endpoints while moving slices into lane triplets."""
    kernels = sorted((e for e in events if e["ph"] == "X" and e["tid"] >= 4),
                     key=lambda e: e["ts"])
    streams = Counter(k["args"].get("physical_stream") for k in kernels)
    primary = streams.most_common(1)[0][0]
    layers = layer_track(kernels, primary)
    result = [dict(ph="X", tid=1, cat="Layer", ts=start, dur=end-start, name=name,
                   args=dict(scope="model progress")) for name, (start, end) in layers.items()]
    ops = {}
    for e in events:
        if e.get("cat") == "Operator" and e["ph"] == "X":
            a = e["args"]
            for op in a.get("concurrent", [a]):
                if op.get("graph_node"):
                    ops[op["graph_node"]] = op
    free = [0] * peak
    anchors, spans = {}, {}
    for k in kernels:
        ts, dur, a = k["ts"], k["dur"], k["args"]
        stream = a.get("physical_stream")
        available = [i for i, stop in enumerate(free) if stop <= ts]
        # Reserve the first lane for the dominant stream whenever possible.
        lane = min(available, key=lambda i: ((i == 0) != (stream == primary), i))
        free[lane] = ts + dur
        tid = 4 + lane*3
        anchors[k["tid"], ts] = tid
        result.append(dict(k, tid=tid))
        key = a.get("graph_node")
        op = ops.get(key, a)
        module = a.get("module", "Other")
        stack = a.get("python_stack") or ""
        if module.lower() == "engram" or (module == "Other" and
                ("/engram/" in stack or " in prepare_engram" in stack)):
            module = "Engram"
        if module != a.get("module"):
            a["captured_module"] = a.get("module")
            a["module"] = module
        scope = a["layer"] if a["layer"].startswith("Layer ") else None
        for row, cat, identity, label, details in (
            (tid-2, "Module", (scope, module, stream), module, dict(physical_stream=stream)),
            (tid-1, "Operator", (key or a.get("device_node", ts), stream),
             op.get("operator") or k.get("name", "Unknown"), op),
        ):
            prev, span = spans.get(row, (None, None))
            if prev == identity and span["ts"] + span["dur"] == ts:
                span["dur"] += dur
                continue
            span = dict(ph="X", tid=row, cat=cat, name=label, ts=ts, dur=dur,
                        args=dict(details, physical_stream=stream, module=module))
            spans[row] = identity, span
            result.append(span)
    for e in events:
        if e["ph"] in ("s", "f"):
            result.append(dict(e, tid=anchors[e["tid"], e["ts"]]))
    return result, layers
