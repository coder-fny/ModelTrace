"""Cross-view navigation for the two-group comparison."""
import json
from pathlib import Path


def match_ids(trace):
    """Expose the same searchable key on both sides without adding flows."""
    for e in trace["traceEvents"]:
        if e["ph"] != "X" or e["cat"] != "Operator":
            continue
        a = e["args"]
        keys = [f'{a["case_index"]}/{op["graph_node"]}' for op in a.get("concurrent", [a])
                if op.get("graph_node")]
        if keys:
            a["match_id"] = keys
            e["name"] += " [" + ", ".join(keys) + "]"


def match_lines(trace):
    """One navigation flow per matched operator, independent of tensor edges."""
    events = trace["traceEvents"]
    actual, ideal = {}, {}
    for e in events:
        if e["ph"] != "X" or e["cat"] != "Operator":
            continue
        a = e["args"]
        calls = a.get("concurrent", [a])
        for op in calls:
            if not op.get("graph_node"):
                continue
            key = (a["case_index"], op["graph_node"])
            if e["pid"] == 2:
                ideal[key] = e
            elif e["pid"] == 1:
                # Prefer an unshared slice, then the earliest fragment of a call.
                rank = (len(calls), e["ts"])
                if key not in actual or rank < actual[key][0]:
                    actual[key] = (rank, e)
    serial = max((e["id"] for e in events if e["ph"] == "s"), default=0)
    for key, target in ideal.items():
        if key not in actual:
            continue
        start, end = sorted((actual[key][1], target), key=lambda e: e["ts"])
        serial += 1
        case, node = key
        common = dict(id=serial, cat="OperatorMatch", name=f"Match {case}/{node}",
                      args=dict(case_index=case, graph_node=node, relation="same operator"))
        events.append(dict(common, ph="s", pid=start["pid"], tid=start["tid"], ts=start["ts"]))
        events.append(dict(common, ph="f", pid=end["pid"], tid=end["tid"], ts=end["ts"], bp="e"))


def html(trace):
    """Ship only the display fields, without embedding the full raw capture."""
    scenes = [dict(phase=v["phase"], rows=[], ops={}, links=[]) for v in trace["views"]]
    fields = ("graph_node", "operator", "layer", "module", "inputs", "outputs",
              "inputs_actual", "outputs_actual", "consumers", "producers", "physical_streams",
              "python_stack", "kernels")
    anchors = {}
    for e in trace["traceEvents"]:
        if e["ph"] != "X" or e["tid"] == 1:
            continue
        a = e["args"]
        scene = scenes[a["case_index"]-1]
        keys = []
        if e["cat"] == "Operator":
            for op in a.get("concurrent", [a]):
                k = op.get("graph_node")
                if k:
                    keys.append(k)
                    scene["ops"][k] = {field: op.get(field) for field in fields}
                    scene["ops"][k]["ideal"] = e["pid"] == 2
        elif a.get("graph_node"):
            keys.append(a["graph_node"])
        anchors[e["pid"], e["tid"], e["ts"]] = (a["case_index"], len(scene["rows"]))
        scene["rows"].append([e["pid"], e["tid"], e["ts"], e["dur"], e["name"], keys,
                              a.get("device_node"), a.get("physical_stream")])
    starts = {}
    for e in trace["traceEvents"]:
        if e.get("cat") != "DataFlow" or e["ph"] not in ("s", "f"):
            continue
        case, row = anchors[e["pid"], e["tid"], e["ts"]]
        if e["ph"] == "s":
            starts[e["id"]] = (case, e["pid"], row)
        else:
            src_case, pid, src = starts.pop(e["id"])
            if (src_case, pid) != (case, e["pid"]):
                raise ValueError("Dependency crosses views or captures")
            scenes[case-1]["links"].append([src, row])
    template = Path(__file__).with_name("linked.html").read_text()
    return template.replace("__SCENES__", json.dumps(scenes, ensure_ascii=False).replace("<", r"\u003c"))
