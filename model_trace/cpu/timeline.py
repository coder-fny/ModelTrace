"""Project a single-thread eager CPU profile onto a logical operator clock."""
import json
from collections import defaultdict

# These annotations model operators whose only implementation is allocation.
PROXIES = {"sim::mhc_pre_norm", "sim::mhc_post", "sim::sparse_attention_output"}
SKIP = {"PythonDispatchMode", "PythonSubclass", "detach", "aten::detach",
        "aten::empty", "aten::empty_like", "aten::new_empty", "aten::empty_strided",
        "aten::empty_permuted", "aten::set_", "aten::to", "aten::_to_copy",
        "aten::as_strided", "aten::alias", "aten::view", "aten::_unsafe_view",
        "aten::reshape", "aten::flatten", "aten::unsqueeze", "aten::expand"}


def static_trace(profile):
    tracks = defaultdict(list)
    output = []
    for e in profile["traceEvents"]:
        if e["ph"] == "M":
            label = e["args"]["name"]
            if e["name"] == "thread_name":
                label = "Static Forward | 1 us per operator"
            else:
                label = label.replace("CPU FakeTensor", "STATIC")
            output.append(dict(e, args={"name": label}))
        elif e["ph"] == "X":
            tracks[e["pid"], e["tid"]].append(e)

    for events in tracks.values():
        # Keep only outer calls: e.g. linear contains mm and dispatcher re-entry.
        clock = 0
        scopes = []
        skip_until = -1
        for e in sorted(events, key=lambda x: (x["ts"], -x["dur"])):
            start = round(e["ts"] * 1000)
            end = round((e["ts"] + e["dur"]) * 1000)
            if start < skip_until:
                continue
            while scopes and scopes[-1][0] <= start:
                _, parent = scopes.pop()
                parent["dur"] = clock - parent["ts"]
            name = e["name"]
            args = {k: v for k, v in e.get("args", {}).items()
                    if k not in ("External id", "Record function id", "Ev Idx")}
            event = dict(e, ts=clock, args=args)
            if e["cat"] == "user_annotation" and name not in PROXIES:
                event.update(name=name.replace("CPU FakeTensor", "STATIC"), cat="scope")
                scopes.append((end, event))
                output.append(event)
                continue
            if name in ("PythonDispatchMode", "PythonSubclass"):
                continue
            skip_until = end
            if name in SKIP or name.startswith("prims::"):
                continue
            event.update(cat="model_op", dur=1)
            args["operator_index"] = clock
            if name in PROXIES or name.startswith("model_trace::"):
                args["simulated"] = True
            output.append(event)
            clock += 1
        for _, parent in scopes:
            parent["dur"] = clock - parent["ts"]
    return dict(profile, traceEvents=[e for e in output if e.get("dur", 1) > 0],
                timing="Static order only. One synthetic microsecond per operator; scope widths count operators.")


def write_trace(path, profile, timing):
    if timing == "static":
        profile = static_trace(profile)
    path.write_text(json.dumps(profile, ensure_ascii=False), encoding="utf-8")
