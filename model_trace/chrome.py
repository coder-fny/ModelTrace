"""Chrome Trace Event export. One equal-width step per NPU task, aligned layer, module and operator tracks."""
import json
from pathlib import Path
from model_trace.device_shapes import project


def dimension(x):
    if not isinstance(x, str):
        return str(x)
    if x == "B+1":
        return "bs+1"
    factor, _, suffix = x.partition("B")
    return (factor + "*" if factor else "") + "bs" + suffix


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
        if parallel.get("tp", 1) > 1:
            title += " | simulated TP · replicated collectives"
        if parallel.get("cp", 1) > 1:
            title += " | local KV history only · replicated query"
        if case.get("virtual_ep"):
            title += " | simulated EP · balanced routing · dummy weights"
        events.append(dict(ph="M", pid=pid, tid=0, name="process_name", args=dict(name=title)))
        for tid, label in ((1, "Layers"), (2, "Modules"), (3, "Operators")):
            events.append(dict(ph="M", pid=pid, tid=tid, name="thread_name",
                               args=dict(name=label)))
            events.append(dict(ph="M", pid=pid, tid=tid, name="thread_sort_index",
                               args=dict(sort_index=tid)))
        span = module_span = None
        for order, task in enumerate(tasks):
            stream = task["stream"]
            layer = task["layer"]
            # Preserve launch order even if a layer reappears on another stream.
            if span is None or span["name"] != layer:
                span = dict(ph="X", pid=pid, tid=1, cat="Layer", name=layer, ts=order, dur=0)
                events.append(span)
                module_span = None
            span["dur"] += 1
            module = task["module"]
            if module_span is None or module_span["name"] != module:
                module_span = dict(ph="X", pid=pid, tid=2, cat="Module", name=module,
                                   ts=order, dur=0, args=dict(layer=layer))
                events.append(module_span)
            module_span["dur"] += 1
            rule = task["rule"]
            args = dict(bs=batch, order=order, layer=layer, module=module, kernel=task["name"],
                        operator=task["op"], stream=stream, dispatch_id=task["dispatch_id"],
                        context=case.get("context"), **parallel)
            if task.get("python_stack"):
                args["python_stack"] = task["python_stack"]
                args["stack_source"] = task["stack_source"]
            else:
                args["stack_source"] = "unavailable"
            if task.get("scope"):
                args["scope"] = task["scope"]
            if task.get("operands"):
                args["triton_operands"] = {k: shapes([v]) for k, v in task["operands"].items()}
            if rule:
                if rule.get("dependency"):
                    args["shape_inference"] = "tensor_dependency"
                args = dict(inputs=shapes(rule["inputs"]), outputs=shapes(rule["outputs"]), **args)
                for field in ("inputs", "outputs"):
                    args[field+"_actual"] = shapes(project(rule[field], batch))
            else:
                args.update(inputs_actual=shapes(task["inputs"]), shape_status="operands_only" if task.get("operands") else "unresolved")
            name = task["label"]
            if task["op"] == "npu.npu_grouped_matmul.default":
                name = {"up": "GMM Up", "down": "GMM Down"}.get(name, "GMM")
            events.append(dict(ph="X", pid=pid, tid=3, cat="NPU",
                               name=name, ts=order, dur=1, args=args))
    return dict(traceEvents=events, displayTimeUnit="ms",
                timing="Ordinal only. One step per NPU task across all layers. No measured latency.")


def write(output, cases):
    Path(output).write_text(json.dumps(profile(cases), ensure_ascii=False, allow_nan=False))
