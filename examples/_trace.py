"""Read the compact device lane for diagnostics that require --artifacts."""
import json


def compact_events(folder):
    path = folder / "trace_compact.json"
    if not path.exists():
        path = folder / "trace_view.json"
    events = json.loads(path.read_bytes())["traceEvents"]
    # Track 3 holds modules or operators in the comparison and stream views.
    labels = {e["args"]["name"] for e in events if e.get("ph") == "M"
              and e.get("name") == "thread_name" and e.get("tid") == 3}
    if labels != {"Kernels"}:
        raise ValueError("Expected a compact trace. Capture with --artifacts or export with --compact.")
    return events
