"""Chrome Trace Event export. Times are in microseconds, one process per capture."""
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
        origin = min(t["ts"] for t in tasks)
        parallel = case.get("parallel", {})
        title = f'{case.get("model")} | bs={batch} | ctx={case.get("context")}'
        if parallel:
            title += " | " + " ".join(f"{k.upper()}={v}" for k,v in parallel.items())
        events.append(dict(ph="M", pid=pid, tid=0, name="process_name", args=dict(name=title)))
        streams = {}
        for task in tasks:
            stream = task["stream"]
            if stream not in streams:
                tid = streams[stream] = len(streams)+1
                events.append(dict(ph="M", pid=pid, tid=tid, name="thread_name",
                                   args=dict(name=f"NPU Stream {stream}")))
            rule = task["rule"]
            args = dict(bs=batch, layer=task["layer"], kernel=task["name"],
                        operator=task["op"], stream=stream, dispatch_id=task["dispatch_id"],
                        context=case.get("context"), **parallel)
            if rule:
                for field in ("inputs", "outputs"):
                    args[field] = shapes(rule[field])
                    args[field+"_actual"] = shapes(project(rule[field], batch))
            else:
                args.update(inputs_actual=shapes(task["inputs"]), shape_status="unresolved")
            name = f'{task["layer"]} / {task["label"]} · {task["name"]}'
            events.append(dict(ph="X", pid=pid, tid=streams[stream], cat="NPU",
                               name=name, ts=round(task["ts"]-origin, 6),
                               dur=task["dur"], args=args))
    return dict(traceEvents=events, displayTimeUnit="ms",
                timing="Measured device tasks in us. Independent captures aligned to their first task.")


def write(output, cases):
    Path(output).write_text(json.dumps(profile(cases), ensure_ascii=False, allow_nan=False))
