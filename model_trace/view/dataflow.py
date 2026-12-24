"""Project recorded tensor dependencies onto visible operator invocations."""
from collections import defaultdict


def project(calls, visible):
    # Keep the nearest visible producers. Hidden calls include both view
    # operations and calls without a compute kernel (e.g. copies).
    frontier, writes = {}, {}
    edges = {}
    for node in calls:
        current = node["id"]
        inputs = node["inputs"]
        call = node["call"]
        reads = {ref["edge"] for ref in call["reads"]} if "reads" in call else range(len(inputs))
        upstream = {}
        for i in sorted(reads):
            entry = inputs[i]
            meta = entry["tensor"]
            storage = meta.get("storage_id")
            sources = [(entry["id"], "input")]
            writer = writes.get(storage)
            if writer and writer != entry["id"] and writer in node["deps"]:
                sources.append((writer, "storage_write"))
            for src, kind in sources:
                for origin, (via, alias) in frontier.get(src, {}).items():
                    reason = "storage_write" if alias else kind
                    if current in visible:
                        items = edges.setdefault((origin, current), [])
                        items.append(dict(input=i, tensor=meta.get("tensor_id"), storage=storage,
                                          via=via, kind=reason))
                    else:
                        # One witness per source prevents exponential growth at joins.
                        path = (via + [current], reason == "storage_write")
                        if origin not in upstream or len(path[0]) < len(upstream[origin][0]):
                            upstream[origin] = path
        frontier[current] = {current: ([], False)} if current in visible else upstream
        for ref in call.get("writes", []):
            storage = inputs[ref["edge"]]["tensor"].get("storage_id")
            if storage is not None:
                writes[storage] = current
    return edges


def connect(trace, cases, focus=None):
    """One flow per operator pair. Anchor to device cells, not CPU timestamps."""
    events = trace["traceEvents"]
    summaries = []
    flow = 0
    for pid, case in enumerate(cases, 1):
        cells = defaultdict(list)
        operators = []
        for e in events:
            if e["pid"] != pid or e["ph"] != "X":
                continue
            if e["cat"] == "Operator":
                operators.extend(e["args"].get("concurrent", [e["args"]]))
            elif e["cat"] not in ("Layer", "Module") and e["args"].get("graph_node"):
                cells[e["args"]["graph_node"]].append(e)
        if not cells or not case.get("flow_calls"):
            raise ValueError("Data flow requires a native execution graph with mapped calls")
        edges = project(case["flow_calls"], cells)
        parents, children = defaultdict(list), defaultdict(list)
        drawn, skipped = 0, []
        for (src, dst), evidence in edges.items():
            parents[dst].append(src)
            children[src].append(dst)
            if focus and focus not in (src, dst):
                continue
            a = max(cells[src], key=lambda e: e["ts"] + e["dur"])
            b = min(cells[dst], key=lambda e: e["ts"])
            # Bind both flow records to the exact slice keys used by viewers.
            # Keep the overlap guard independent of the presentation anchors.
            start, end = a["ts"], b["ts"]
            if start + a["dur"] > end:
                skipped.append([src, dst])
                continue
            flow += 1
            drawn += 1
            info = dict(source=src, target=dst, inputs=evidence)
            common = dict(name="Tensor flow", cat="DataFlow", id=flow, pid=pid, args=info)
            events.append(dict(common, ph="s", tid=a["tid"], ts=start))
            events.append(dict(common, ph="f", tid=b["tid"], ts=end, bp="e"))
        for args in operators + [e["args"] for group in cells.values() for e in group]:
            key = args.get("graph_node")
            if key:
                args.update(producers=parents[key], consumers=children[key])
        summaries.append(dict(pid=pid, calls=len(cells), edges=len(edges), arrows=drawn,
                              unplaced=skipped, focus=focus))
    if focus and not any(s["arrows"] or s["unplaced"] for s in summaries):
        raise ValueError(f"No visible dependency for {focus}")
    trace["dataflow"] = summaries
    return trace


def explorer(trace, cases, focus=None):
    """Self-contained local inspector, with one node per invocation."""
    from pathlib import Path
    import json

    payload = []
    for pid, case in enumerate(cases, 1):
        calls = {}
        for e in trace["traceEvents"]:
            if e["pid"] != pid or e["ph"] != "X" or e["cat"] in ("Layer", "Module", "Operator"):
                continue
            a = e["args"]
            key = a.get("graph_node")
            if not key:
                continue
            item = calls.setdefault(key, dict(id=key, op=a["operator"], layer=a["layer"],
                module=a["module"], inputs=a["producers"], outputs=a["consumers"], kernels=[],
                streams=[], simulated=a.get("simulated", False), case_id=a.get("case_id")))
            item["kernels"].append(a.get("kernel", e["name"]))
            stream = a.get("physical_stream", a.get("stream"))
            if stream not in item["streams"]:
                item["streams"].append(stream)
        for n in case["flow_calls"]:
            if n["id"] in calls:
                calls[n["id"]]["shapes"] = [i["tensor"].get("shape") for i in n["inputs"]]
        links = {s+">"+t: evidence for (s,t),evidence in project(case["flow_calls"], calls).items()}
        payload.append(dict(phase=case["parallel"].get("phase", str(pid)), model=case["model"],
                            nodes=calls, links=links, focus=focus))
    template = Path(__file__).with_name("dataflow.html").read_text()
    return template.replace("__PAYLOAD__", json.dumps(payload, ensure_ascii=False).replace("<", r"\u003c"))


def space_lanes(trace, gap=4):
    """Reserve blank rows for viewers that infer track height from trace events."""
    if not 0 <= gap <= 20:
        raise ValueError("Expected 0 to 20 spacer rows")
    if not gap:
        return
    events = trace["traceEvents"]
    first = set()
    # Use integer IDs in display order even in importers ignoring thread_sort_index.
    for event in events:
        lane = event["tid"] - 4
        if lane < 0:
            continue
        pid = event["pid"]
        tid = event["tid"] + lane * gap
        event["tid"] = tid
        if event["name"] == "thread_sort_index" and event["ph"] == "M":
            event["args"]["sort_index"] = tid
        if lane and (pid, tid) not in first:
            first.add((pid, tid))
    for pid, tid in sorted(first):
        for row in range(tid - gap, tid):
            meta = dict(pid=pid, tid=row)
            events.append(dict(meta, ph="M", name="thread_name", args={"name": " "}))
            events.append(dict(meta, ph="M", name="thread_sort_index", args={"sort_index": row}))
            # Metadata alone can be discarded by importers. This display marker
            # occupies one nanosecond at the origin, with no graph or task ID.
            events.append(dict(meta, ph="X", name=" ", cat="Layout", ts=0, dur=.001,
                               args={"layout_only": True}))
    # Register spacer tracks before the next kernel in import order too.
    events.sort(key=lambda e: (0, e["pid"], e["tid"]) if e["ph"] == "M" else (1,))
    trace["kernel_gap_rows"] = gap


def timeline_html(trace, cases, focus=None):
    """Render measured overlap cells and route dependencies in the space between lanes."""
    import json
    from pathlib import Path

    payload = []
    for pid, case in enumerate(cases, 1):
        rows, links, index = [], [], {}
        for e in trace["traceEvents"]:
            if e["pid"] != pid:
                continue
            a = e["args"]
            if e["ph"] == "X":
                row = [e["tid"]-1, e["ts"], e["dur"], e["name"]]
                if e["tid"] >= 4:
                    row.append({k: a.get(k) for k in ("graph_node", "operator", "physical_stream",
                                "inputs", "outputs", "producers", "consumers", "case_id", "device_node")})
                    for step in range(e["ts"], e["ts"]+e["dur"]):
                        index[e["tid"], step] = len(rows)
                rows.append(row)
        starts = {}
        for e in trace["traceEvents"]:
            if e["pid"] == pid and e["ph"] in ("s", "f"):
                cell = index[e["tid"], int(e["ts"])]
                if e["ph"] == "s":
                    starts[e["id"]] = cell
                else:
                    links.append([starts.pop(e["id"]), cell])
        payload.append(dict(model=case["model"], phase=case["parallel"].get("phase", str(pid)),
                            rows=rows, links=links, focus=focus))
    template = Path(__file__).with_name("flow_timeline.html").read_text()
    return template.replace("__TRACE__", json.dumps(payload, ensure_ascii=False).replace("<", r"\u003c"))
