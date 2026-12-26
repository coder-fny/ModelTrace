"""Join baseline and replay CANN exports by original call and within-call ordinal."""
import argparse
from collections import Counter, defaultdict, deque
from decimal import Decimal
import json
from itertools import zip_longest
from pathlib import Path

from model_trace.graph.profiler import device_index, device_rows, signature
from model_trace.graph.correlation import load_case

from examples._trace import compact_events


def align_streams(original, captured):
    # Preserve original indices across independent streams. Never reorder within a stream.
    streams = defaultdict(deque)
    for i, row in enumerate(original):
        streams[row["stream"]].append(i)
    by_time, moved = {}, []
    for position, row in enumerate(captured):
        if not row or not streams[row["stream"]]:
            raise ValueError(f"Unmatched device task at captured position {position}")
        offset = streams[row["stream"]].popleft()
        if signature(original[offset]) != signature(row):
            raise ValueError(f"Stream sequence differs at baseline {offset}, captured {position}")
        if position != offset:
            moved.append(dict(baseline=offset, captured=position, stream=row["stream"], kernel=row["name"]))
        by_time[row["stream"], row["task"], row["start"]] = offset
    if any(streams.values()):
        raise ValueError("Baseline has additional device tasks")
    return by_time, moved


def compare(folder, baseline):
    def read(file):
        return json.loads((folder / file).read_text())

    case = load_case(folder)
    original = device_rows(baseline)
    captured = [t["device_row"] for t in case["tasks"] if t["kind"].startswith(("AI_", "MIX_", "KERNEL_"))]
    by_time, moved = align_streams(original, captured)
    replay = read("replay.json")
    if replay["graph_id"] != read("cases.json")["graph_id"]:
        raise ValueError("Replay and cases belong to different graphs")
    index = device_index(folder, "profile_device.csv")
    results = {r["case_id"]: r for r in replay["results"]}
    calls = defaultdict(list)
    events = compact_events(folder)
    for e in events:
        if e["ph"] == "X" and e["tid"] == 3 and not e["args"].get("simulated"):
            calls[e["args"]["graph_node"]].append(e["args"])
    if not calls:
        raise ValueError("No captured calls")
    visible = [e["args"]["device"] for e in events
               if e["ph"] == "X" and e["tid"] == 3 and e["args"].get("device")]
    expected = [t["device_row"] for t in case["tasks"] if t.get("device_row") and
                (t["parent"] is None or (case["nodes"][t["parent"]].get("op_context") or {}).get("source") != "simulated")]
    if visible != expected:
        raise ValueError("Trace view and original non-simulated kernel sequence differ")
    rows, sequences = [], Counter()
    for node, group in calls.items():
        result = results[group[0]["case_id"]]
        tasks = result.get("device_tasks", [])
        equal = result["status"] == "passed" and [t["kernel"] for t in tasks] == [e["kernel"] for e in group]
        sequences["equal" if equal else "different"] += 1
        for pos, (event, task) in enumerate(zip_longest(group, tasks)):
            source = (event or {}).get("device")
            offset = by_time[source["stream"], source["task"], source["start"]] if source else None
            a = original[offset] if source else None
            b = index.get((task["physical_stream"], task["task_id"], Decimal(task["start"]), task["kernel"])) if task else None
            if not equal:
                status = "sequence_mismatch"
            elif not a and not b and "DMA" in task["kind"]:
                status = "dma"
            elif not a or not b:
                status = "unlinked"
            elif any(a[s] is not None and b[s] is not None and a[s] != b[s] for s in ("input", "output")):
                status = "different"
            elif any(r[s] is None for r in (a,b) for s in ("input","output")):
                status = "partial"
            else:
                status = "equal"
            rows.append(dict(node=node, case_id=result["case_id"], operator=result["op"], position=pos,
                             slot=(event or {}).get("order"), baseline_index=offset, status=status,
                             expected=(event or {}).get("kernel"), actual=(task or {}).get("kernel"),
                             baseline=a, replay=b))
    summary = dict(baseline_count=len(original), global_order_equal=not moved,
                   stream_order_equal=True, changed_positions=len(moved), calls=sequences, tasks=Counter(r["status"] for r in rows),
                   cases=len({r["case_id"] for r in rows}))
    (folder / "kernel_comparison.json").write_text(json.dumps(dict(summary=summary, changed_positions=moved, rows=rows), indent=2))
    print(folder, summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("baseline", type=Path)
    args = parser.parse_args()
    counts = compare(args.folder, args.baseline)["tasks"]
    if set(counts) - {"equal", "partial", "dma"}:
        raise SystemExit(1)
