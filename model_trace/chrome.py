"""Chrome Trace Event export. One equal-width step per NPU task, one track per layer."""
import json
from pathlib import Path
from model_trace.device_shapes import project


def dimension(x):
    if not isinstance(x, str):
        return str(x)
    if x == "B+1":
        return "bs+1"
    return "bs" if x == "B" else x[:-1]+"*bs"


def shapes(values):
    return " ".join("["+", ".join(map(dimension, dims))+"]" for dims in values)


def profile(cases):
    events = []
    for pid, case in enumerate(cases, 1):
        tasks = case["tasks"]
        batch = case["tokens"]
        parallel = case.get("parallel", {})
        title = f'{case.get("model")} | bs={batch} | ctx={case.get("context")}'
        if parallel:
            title += " | " + " ".join(f"{k.upper()}={v}" for k,v in parallel.items())
        events.append(dict(ph="M", pid=pid, tid=0, name="process_name", args=dict(name=title)))
        tracks = {}
        positions = {}
        for order, task in enumerate(tasks):
            stream = task["stream"]
            layer = task["layer"]
            if layer not in tracks:
                tid = tracks[layer] = len(tracks)+1
                positions[layer] = 0
                events.append(dict(ph="M", pid=pid, tid=tid, name="thread_name",
                                   args=dict(name=layer)))
                events.append(dict(ph="M", pid=pid, tid=tid, name="thread_sort_index",
                                   args=dict(sort_index=tid)))
            rule = task["rule"]
            args = dict(bs=batch, order=order, layer=task["layer"], kernel=task["name"],
                        operator=task["op"], stream=stream, dispatch_id=task["dispatch_id"],
                        context=case.get("context"), **parallel)
            if rule:
                args = dict(inputs=shapes(rule["inputs"]), outputs=shapes(rule["outputs"]), **args)
                for field in ("inputs", "outputs"):
                    args[field+"_actual"] = shapes(project(rule[field], batch))
            else:
                args.update(inputs_actual=shapes(task["inputs"]), shape_status="unresolved")
            name = task["label"]
            if task["op"] == "npu.npu_grouped_matmul.default":
                name = {"up": "GMM Up", "down": "GMM Down"}.get(name, "GMM")
            events.append(dict(ph="X", pid=pid, tid=tracks[layer], cat="NPU",
                               name=name, ts=positions[layer], dur=1, args=args))
            positions[layer] += 1
    return dict(traceEvents=events, displayTimeUnit="ms",
                timing="Ordinal only. One step per NPU task within each layer. No measured latency.")


def write(output, cases):
    Path(output).write_text(json.dumps(profile(cases), ensure_ascii=False, allow_nan=False))
