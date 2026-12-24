"""Opt-in discovery of native Python entry points around direct launches."""
from contextlib import contextmanager
import inspect
import sys

ROOTS = ("vllm_ascend.", "ops.", "tile_kernels.", "deep_gemm.")


def entry(frame):
    module = frame.f_globals.get("__name__", "")
    if not module.startswith(ROOTS):
        return
    fn = frame.f_globals.get(frame.f_code.co_name)
    if inspect.isfunction(fn) and fn.__code__ is frame.f_code:
        return module + "." + fn.__name__


@contextmanager
def observe(rec, args):
    import torch
    plan_file = getattr(args, "native_plan", None)
    if not getattr(args, "discover_native", False) and not plan_file:
        yield
        return
    import json
    from torch.utils._python_dispatch import _disable_current_modes
    from model_trace.recording.native_call import begin, finish
    selected = set(json.loads(plan_file.read_text())) if plan_file else None
    folder = args.output / "native_blobs"
    if not getattr(args, "snapshot_native", False):
        folder = None
    elif plan_file:
        folder.mkdir(mode=0o700, exist_ok=True)
    cache, active = {}, {}
    count = 0

    def snapshot(fn, *values):
        with _disable_current_modes(), torch.profiler.record_function("MTControl/native_snapshot"):
            return fn(*values)

    def profile(frame, event, value):
        nonlocal count
        if event == "return":
            if frame in active:
                marker, state = active.pop(frame)
                marker.__exit__(None, None, None)
                if state is not None:
                    snapshot(finish, rec, state, value, folder)
        elif event == "call":
            code = frame.f_code
            if code not in cache:
                cache[code] = entry(frame)
            path = cache[code]
            if path and (selected is None or (path in selected and not active)):
                state = None
                tag = "MTNative/" + path
                if selected is not None:
                    state = snapshot(begin, rec, frame, path, count, folder)
                    tag = "MTEntry/" + state[0]["id"]
                    count += 1
                marker = torch.profiler.record_function(tag)
                marker.__enter__()
                active[frame] = marker, state
    old = sys.getprofile()
    sys.setprofile(profile)
    try:
        yield
    finally:
        sys.setprofile(old)


def plan(case):
    """Select the deepest public Python frame surrounding each orphan task."""
    paths = {}
    for task in case["tasks"]:
        scope = task["scope"]
        if not task.get("device_row") or task["parent"] is not None or "launch_id" in scope:
            continue
        for path in scope.get("MTNative", ()):
            if not path.rsplit(".", 1)[-1].startswith("_"):
                paths.setdefault(path, []).append(task["name"])
                break
    return paths


if __name__ == "__main__":
    import json
    from pathlib import Path
    from model_trace.graph.correlation import load_case
    folder = Path(sys.argv[1])
    case = load_case(folder)
    selected = plan(case)
    (folder / "native_plan.json").write_text(json.dumps(selected, indent=2))
    print({p:len(names) for p,names in selected.items()})
