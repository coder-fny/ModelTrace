"""Compare device tasks from two otherwise identical Ascend runs."""
from contextlib import ExitStack, contextmanager
from collections import Counter, defaultdict
from decimal import Decimal
import csv
from pathlib import Path
from unittest.mock import patch
import hashlib
import json
import shutil


@contextmanager
def baseline_transport(transport, ep):
    import torch
    import torch_npu
    from model_trace.communication import MC2

    def adapter(func):
        def exchange(*args, **kwargs):
            return transport.invoke(func, args, kwargs)
        return exchange

    with ExitStack() as stack:
        if ep > 1:
            for op in MC2:
                name = op.split(".")[1]
                stack.enter_context(patch.object(torch_npu, name, adapter(getattr(torch.ops.npu, name).default)))
        yield


def audit_setup(args, prof):
    import torch
    import torch_npu
    from importlib.metadata import version
    config = dict(scenario=args.scenario, model=str(args.model),
                  config_sha256=hashlib.sha256((args.model / "config.json").read_bytes()).hexdigest(),
                  torch=torch.__version__, torch_npu=torch_npu.__version__, vllm=version("vllm"),
                  ascend=version("vllm-ascend"), device=torch.npu.get_device_name(0),
                  command=args.serve_file.read_text() if args.serve_file else args.serve_command)
    (args.output / "audit.json").write_text(json.dumps(dict(mode=args.audit, controls=args.capture_controls,
                                                         config=config), indent=2))
    return profiler_options(args.output, prof)


def profiler_options(directory, prof):
    root = directory / "profiler"
    if root.exists():
        raise FileExistsError(f"Use a fresh output directory for profiler data: {root}")
    return dict(on_trace_ready=prof.tensorboard_trace_handler(str(root.resolve())),
                experimental_config=prof._ExperimentalConfig(profiler_level=prof.ProfilerLevel.Level1,
                                                              data_simplification=False))


def collect(directory):
    root = directory / "profiler"
    for src, dst in [("trace_view.json", "trace.json"), ("kernel_details.csv", "kernel_details.csv")]:
        matches = list(root.rglob(src))
        if len(matches) != 1:
            raise RuntimeError(f"Expected one {src} under {root}, got {matches}")
        shutil.copyfile(matches[0], directory / dst)


def read_json(path):
    return json.loads(path.read_text())


def device_rows(folder, filename="kernel_details.csv"):
    """Keep only CANN kernel rows. Separate memory copies and synchronization."""
    with (folder / filename).open(encoding="utf-8-sig", newline="") as f:
        rows = []
        for entry in csv.DictReader(f):
            row = dict(name=entry["Name"], op=entry["Type"], core=entry["Accelerator Core"],
                       stream=int(entry["Stream ID"]), task=int(entry["Task ID"]),
                       start=entry["Start Time(us)"].strip())
            if entry.get("Duration(us)"):
                row["duration_us"] = entry["Duration(us)"].strip()
            for side in ("Input", "Output"):
                dims = entry[side+" Shapes"].strip()
                # Preserve empty scalar axes and optional slots, including trailing ones.
                row[side.lower()] = None if dims in ("N/A", "", "NULL") else dims.strip('"').split(";")
                for attr in ("Data Types", "Formats"):
                    field = entry.get(side+" "+attr, "").strip()
                    if field:
                        row[side.lower()+"_"+attr.lower().replace(" ", "_")] = field.split(";")
            rows.append(row)
    if not rows:
        raise ValueError("Empty device kernel export")
    return sorted(rows, key=lambda r: Decimal(r["start"]))


def device_index(folder, filename="kernel_details.csv"):
    rows = device_rows(folder, filename)
    index = {(r["stream"], r["task"], Decimal(r["start"]), r["name"]): r for r in rows}
    if len(index) != len(rows):
        raise ValueError("Duplicate CANN task identity")
    return index


def key(row):
    return row["name"], row["core"], row["op"]


def signature(row):
    return key(row), tuple(row["input"] or ()), tuple(row["output"] or ())


def differences(before, after):
    from difflib import SequenceMatcher
    left, right = [list(map(key, rows)) for rows in (before, after)]
    a, b = Counter(left), Counter(right)
    changed = [dict(kernel=k, off=a[k], on=b[k]) for k in sorted(a.keys() | b.keys()) if a[k] != b[k]]
    streams = defaultdict(lambda: [[], []])
    for i, rows in enumerate((before, after)):
        for r in rows:
            streams[r["stream"]][i].append(r)
    def order(rows):
        return [key(r) for r in rows]
    per_stream = {stream: dict(off=len(x), on=len(y), order_equal=order(x) == order(y),
                               signatures_equal=list(map(signature, x)) == list(map(signature, y)))
                  for stream, (x, y) in streams.items()}
    changes = []
    if left != right:
        for tag, i, j, k, l in SequenceMatcher(None, left, right, autojunk=False).get_opcodes():
            if tag != "equal":
                changes.append(dict(action=tag, off_range=[i, j], on_range=[k, l],
                                    off=left[i:j], on=right[k:l]))
    # Align repeated kernels by occurrence within each stream. Global interleaving
    # can vary across streams even when all stream-local launches are identical.
    def indexed(rows):
        counter = Counter()
        result = {}
        for i, row in enumerate(rows):
            k = (row["stream"], key(row))
            result[k, counter[k]] = (i, row)
            counter[k] += 1
        return result
    lhs, rhs = indexed(before), indexed(after)
    shapes, unknown = [], []
    for ident, (i, x) in lhs.items():
        if ident not in rhs:
            continue
        j, y = rhs[ident]
        for side in ("input", "output"):
            details = dict(off_index=i, on_index=j, kernel=x["name"], side=side,
                           off=x[side], on=y[side])
            if x[side] is None or y[side] is None:
                unknown.append(details)
            if x[side] != y[side]:
                shapes.append(details)
    positions = [dict(index=i, off=x["name"], on=y["name"], off_stream=x["stream"],
                      on_stream=y["stream"], layer=y.get("layer"))
                 for i, (x, y) in enumerate(zip(before, after))
                 if (key(x), x["stream"]) != (key(y), y["stream"])]
    return dict(position_changes=positions,
                interleaving_only=bool(positions) and all(s["signatures_equal"] for s in per_stream.values()),
                off_count=len(left), on_count=len(right), off_types=len(a), on_types=len(b),
                same_types=a.keys() == b.keys(), count_changes=changed, global_order_equal=left == right and not positions,
                order_changes=changes, streams=per_stream, paired=len(lhs.keys() & rhs.keys()),
                shape_changes=shapes, shape_unavailable=unknown)


def link_tasks(folder, rows):
    from model_trace.trace_view import load_case
    case = load_case(folder)
    tasks = {}
    extras = Counter()
    for t in case["tasks"]:
        k = (t["physical_stream"], t["task_id"], Decimal(t["device_ts"]), t["name"])
        if k in tasks:
            raise ValueError(f"Duplicate device key {k}")
        tasks[k] = t
    for index, row in enumerate(rows):
        k = row["stream"], row["task"], Decimal(row["start"]), row["name"]
        task = tasks.pop(k, None)
        row.update(index=index, link="unlinked")
        if not task:
            row["reason"] = "missing_trace_event"
            continue
        scope = task["scope"]
        parent = task["parent"]
        if parent is not None:
            node = case["nodes"][parent]
            ctx = node.get("op_context") or {}
            row.update(link=scope.get("link", "dispatch"), dispatch_id=parent, operator=node["op"],
                       module=node.get("module"), layer=node.get("layer"),
                       stack_id=node.get("python_stack_id"), simulated=ctx.get("source") == "simulated")
        elif "launch_id" in scope:
            idx = scope["launch_id"]
            node = case.get("triton_nodes", {}).get(idx, {})
            row.update(link="triton", launch_id=idx, graph_node=node.get("id"),
                       operator=node.get("op", scope["MTTriton"]),
                       stack_id=case["triton_stack_ids"][idx], module=scope.get("MTModule"),
                       layer=scope.get("MTLayer"))
        else:
            row.update(reason="no_dispatch_or_triton", scope=scope)
        if row.get("stack_id") is not None:
            row["has_stack"] = bool(case["python_stacks"][row["stack_id"]])
    for t in tasks.values():
        extras[t["kind"]] += 1
    return dict(links=Counter(r["link"] for r in rows),
                triton=Counter(r["name"] for r in rows if r["link"] == "triton"),
                no_dispatch=[r for r in rows if "dispatch_id" not in r],
                unlinked=[r for r in rows if r["link"] == "unlinked"],
                no_stack=[r["index"] for r in rows if not r.get("has_stack")],
                simulated_kernels=sum(bool(r.get("simulated")) for r in rows),
                other_trace_tasks=extras)


def trace_inventory(folder, rows, instrumented):
    trace = read_json(folder / "trace.json")
    events = trace if isinstance(trace, list) else trace["traceEvents"]
    markers = Counter(e["name"].split("/")[0] for e in events
                      if e["ph"] == "X" and e["name"].startswith(
                          ("MT/", "MTLayer/", "MTModule/", "MTTriton/", "MTControl/")))
    if bool(markers["MT"]) != instrumented or (not instrumented and markers) or markers["MTControl"]:
        raise ValueError(f"Unexpected instrumentation in {folder}: {markers}")
    tasks = [e for e in events if e["ph"] == "X" and e.get("args", {}).get("Task Type")]
    tasks.sort(key=lambda e: Decimal(str(e["ts"])))
    kernels = [(e["name"], e["args"]["Task Type"], e["args"]["Physic Stream Id"], e["args"]["Task Id"])
               for e in tasks if e["args"]["Task Type"].startswith(("AI_", "MIX_", "KERNEL_"))]
    exported = [(r["name"], r["core"], r["stream"], r["task"]) for r in rows]
    if Counter(kernels) != Counter(exported):
        raise ValueError(f"Device trace and kernel_details.csv disagree in {folder}")
    copies = [(e["name"], e["args"]["Task Type"]) for e in tasks if "DMA" in e["args"]["Task Type"]]
    return dict(markers=markers, task_types=Counter(e["args"]["Task Type"] for e in tasks)), copies


def compare(directory):
    off, on = directory / "off", directory / "on"
    a, b = [read_json(d / "audit.json") for d in (off, on)]
    if (a["mode"], b["mode"]) != ("off", "on") or a["config"] != b["config"]:
        raise ValueError("Baseline and instrumented configurations differ")
    if a["controls"] or b["controls"]:
        raise ValueError("Control snapshots add copy kernels. Run the paired audit without them.")
    before, after = device_rows(off), device_rows(on)
    baseline, copies_before = trace_inventory(off, before, False)
    captured, copies_after = trace_inventory(on, after, True)
    links = link_tasks(on, after)
    diff = differences(before, after)
    diff.update(dma_order_equal=copies_before == copies_after,
                dma_off=len(copies_before), dma_on=len(copies_after))
    failures = []
    if not diff["dma_order_equal"]:
        failures.append("dma_order")
    if not diff["global_order_equal"] or diff["position_changes"]:
        failures.append("global_order")
    if not all(s["order_equal"] for s in diff["streams"].values()):
        failures.append("stream_order")
    if diff["shape_changes"]:
        failures.append("shapes")
    if links["unlinked"] or links["no_stack"]:
        failures.append("incomplete_attribution")
    if any(k.startswith(("AI_", "MIX_", "KERNEL_")) for k in links["other_trace_tasks"]):
        failures.append("kernel_missing_from_csv")
    status = "failed" if failures else "partial" if diff["shape_unavailable"] else "passed"
    report = dict(status=status, failures=failures, config=a["config"], comparison=diff,
                  off=baseline, on=captured, attribution=links)
    for name, value in [("acceptance", report), ("kernels_off", before), ("kernels_on", after)]:
        (directory / (name + ".json")).write_text(json.dumps(value, indent=2, ensure_ascii=False))
    (directory / "acceptance.md").write_text(markdown(report))
    return report


def markdown(report):
    diff, links = report["comparison"], report["attribution"]
    cfg = report["config"]["scenario"]
    lines = [f'# 设备算子验收 · {cfg["phase"]} · {report["status"]}', '',
             f'EP {cfg["ep"]} · rank {cfg["rank"]} · bs {cfg["tokens"]} · '
             f'输入长度 {cfg["query_len"]} · 历史长度 {cfg["context"]}', '',
             '| 检查项 | 关闭采集 | 开启采集 |', '|---|---:|---:|',
             f'| 计算 Kernel 数 | {diff["off_count"]} | {diff["on_count"]} |',
             f'| Kernel 种类 | {diff["off_types"]} | {diff["on_types"]} |',
             f'| DMA 任务 | {diff["dma_off"]} | {diff["dma_on"]} |', '',
             f'种类或次数变化 {len(diff["count_changes"])} 项，全局顺序变化 {len(diff["order_changes"])} 段，'
             f'配对 {diff["paired"]} 项，可见 Shape 变化 {len(diff["shape_changes"])} 项。', '',
             '| 物理流 | 关闭 | 开启 | 顺序一致 |', '|---|---:|---:|---|']
    for stream, check in diff["streams"].items():
        lines.append(f'| {stream} | {check["off"]} | {check["on"]} | {"是" if check["order_equal"] else "否"} |')
    if diff["position_changes"]:
        lines += ["", "## 全局位置差异（从零编号）", ""]
        if diff["interleaving_only"]:
            lines += ["各物理流内的名称、顺序及可见 Shape 一致。跨流交错发生变化。", ""]
        lines += ["| 序号 | 开启时层号 | 关闭时流与 Kernel | 开启时流与 Kernel |", "|---:|---|---|---|"]
        for r in diff["position_changes"][:50]:
            lines.append(f'| {r["index"]} | {r["layer"]} | {r["off_stream"]} · `{r["off"]}` | '
                         f'{r["on_stream"]} · `{r["on"]}` |')
    lines += ['', '## 设备任务归属', '']
    for key, label in (("dispatch", "直接关联 Dispatch"), ("shared_host_to_device_flow", "共享设备流标识关联"),
                       ("triton", "独立 Triton 启动"), ("unlinked", "未找到来源")):
        lines.append(f'- {label} {links["links"].get(key, 0)} 个')
    lines += [f'- 缺 Python 栈 {len(links["no_stack"])} 个',
              f'- 上述任务中有 {links["simulated_kernels"]} 个属于通信模拟的本地实现', '',
              '## 无 Dispatch ID 的 Kernel', '', '| Kernel | 关联方式 | 次数 |', '|---|---|---:|']
    for (name, kind), count in Counter((i["name"], i["link"]) for i in links["no_dispatch"]).most_common():
        lines.append(f'| `{name}` | {kind} | {count} |')
    lines += ['', '## Profiler 未提供的 Shape', '']
    for (name, side), count in Counter((i["kernel"], i["side"]) for i in diff["shape_unavailable"]).most_common():
        lines.append(f'- `{name}` · {side} · {count} 次')
    lines += ['', '采集仅开启算子追踪，未开启控制值快照。两侧均使用单卡模拟通信。'
              '对比仅覆盖 Profiler 导出的字段，详细差异见 [acceptance.json](acceptance.json)。']
    return "\n".join(lines) + "\n"


def main():
    import argparse
    import subprocess
    import sys
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory for a single off/on pair")
    parser.add_argument("--strict", action="store_true", help="Fail on unavailable shape fields too")
    parser.add_argument("--run", nargs=argparse.REMAINDER, help="Run both workers with these native arguments")
    args = parser.parse_args()
    if args.run is not None:
        for mode in ("off", "on"):
            folder = args.directory / mode
            subprocess.run([sys.executable, "-m", "model_trace.native", *args.run, "--audit", mode,
                            "--artifacts", str(folder), "--output", str(folder / (
                                "trace.json" if mode == "off" else "trace_view.json"))], check=True)
    report = compare(args.directory)
    diff = report["comparison"]
    print(report["status"], report["failures"], diff["off_count"], diff["on_count"],
          "shape changes", len(diff["shape_changes"]), "unavailable", len(diff["shape_unavailable"]),
          report["attribution"]["links"])
    if report["failures"] or (args.strict and report["status"] != "passed"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
