"""Measured kernel overlap above layer-aligned ideal operator dependencies."""
from model_trace.view.chrome import multistream
from model_trace.view.dataflow import connect
from model_trace.view.ideal import ideal_trace
from model_trace.view.lanes import split_tracks


def compare(cases):
    result, summaries = [], []
    flow_id = offset = 0
    names = {(1, 1): "Phase", (2, 1): "Phase", (2, 2): "Layers"}
    for index, case in enumerate(cases, 1):
        actual = multistream([case])
        connect(actual, [case])
        phase = case["parallel"].get("phase", str(index))
        bounds = {}
        for e in actual["traceEvents"]:
            if e["ph"] == "X" and e["tid"] >= 4:
                label = e["args"]["layer"]
                start, end = bounds.get(label, (e["ts"], e["ts"]))
                bounds[label] = min(start, e["ts"]), max(end, e["ts"] + e["dur"])
        by_layer = any(label.startswith("Layer ") for label in bounds)
        if not by_layer:
            bounds["Full graph"] = (0, max(end for _, end in bounds.values()))
        ideal = ideal_trace([case], by_layer=by_layer)
        groups = {g["pid"]: g for g in ideal["ideal"]
                  if not by_layer or g["group"].startswith("Layer ")}
        peak = max(e["tid"] for e in actual["traceEvents"])
        unit = max(1000, max(g["steps"] for g in groups.values()) * 10)
        duration = max(end for _, end in bounds.values()) * unit
        title = next((e["args"]["name"] for e in actual["traceEvents"]
                      if e.get("name") == "process_name"), case.get("model", ""))
        for pid in (1, 2):
            result.append(dict(ph="X", pid=pid, tid=1, cat="Phase", ts=offset, dur=duration,
                               name=f"{phase.capitalize()} · {title}", args=dict(phase=phase, case_index=index)))
        layout, layers = split_tracks(actual["traceEvents"], peak-3)
        names[1, 2] = "Layers"
        for i in range(peak-3):
            for row, label in enumerate(("Modules", "Operators", "Kernel"), 3):
                names[1, row+i*3] = f"{label} {i+1}"
        for label in bounds.keys() & layers.keys():
            bounds[label] = layers[label]
        ids = {}
        for e in layout:
            e.update(pid=1, tid=e["tid"]+1, ts=offset + e["ts"]*unit)
            if e["ph"] == "X":
                e["dur"] *= unit
                e["args"] = dict(e["args"], phase=phase, case_index=index)
                if e.get("cat") == "Layer":
                    result.append(dict(e, pid=2))
            else:
                if e["ph"] == "s":
                    flow_id += 1
                    ids[e["id"]] = flow_id
                e["id"] = ids[e["id"]]
            result.append(e)

        # Adjacent layers may overlap in the measured run. Keep each ideal
        # path on one row without overlapping another layer's slices.
        free_at = []
        tracks = {}
        for group_id, g in sorted(groups.items(), key=lambda item: bounds[item[1]["group"]]):
            start, end = bounds[g["group"]]
            for lane in range(1, g["lanes"]+1):
                row = next((i for i, stop in enumerate(free_at) if stop <= start), len(free_at))
                if row == len(free_at):
                    free_at.append(end)
                free_at[row] = end
                tracks[group_id, lane] = 3 + row
        for row in range(len(free_at)):
            names[2, row+3] = f"Operators {row+1}"

        def position(g, step):
            left, right = bounds[g["group"]]
            return offset + left*unit + (right-left)*unit*step//g["steps"]

        ids = {}
        for e in ideal["traceEvents"]:
            if e["pid"] not in groups or e["ph"] == "M":
                continue
            g = groups[e["pid"]]
            step = e["ts"]//10
            e.update(pid=2, tid=tracks[e["pid"], e["tid"]], ts=position(g, step))
            if e["ph"] == "X":
                e["args"].update(phase=phase, case_index=index)
                e["dur"] = (position(g, step+1)-e["ts"])*9//10
                if e["args"]["simulated"]:
                    e["name"] = "[sim] " + e["name"]
            else:
                if e["ph"] == "s":
                    flow_id += 1
                    ids[e["id"]] = flow_id
                e["id"] = ids[e["id"]]
            result.append(e)
        summaries.append(dict(phase=phase, start=offset, duration=duration, actual_lanes=peak-3, ideal_lanes=len(free_at),
                              ideal_groups=[g["group"] for g in groups.values()]))
        offset += duration + unit

    metadata = []
    for pid, name in ((1, "01 实际执行流 · Actual"), (2, "02 理想数据流 · Ideal")):
        metadata.append(dict(ph="M", pid=pid, tid=0, name="process_name", args=dict(name=name)))
        metadata.append(dict(ph="M", pid=pid, tid=0, name="process_sort_index", args=dict(sort_index=pid)))
    for (pid, tid), name in sorted(names.items()):
        metadata.append(dict(ph="M", pid=pid, tid=tid, name="thread_name", args=dict(name=name)))
        metadata.append(dict(ph="M", pid=pid, tid=tid, name="thread_sort_index", args=dict(sort_index=tid)))
    return dict(traceEvents=metadata + result, views=summaries,
                timing="Actual preserves measured kernel overlap. Ideal shows unit-cost tensor "
                       "dependencies within layers, with external inputs ready. Only layer bounds "
                       "are aligned. Display widths do not measure latency.")
