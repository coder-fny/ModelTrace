"""Single-rank EP projections of the DSV4.1 Flash text proxy. No torch required."""
import argparse
import json
from pathlib import Path

from model_trace.bundled import DSV41_SHAPE

from model_trace.routing import routing

EPS = (8, 16, 32, 64)


def template():
    # Use the dimensions of the bundled DSV4.1 Flash proxy graph.
    x, hc = ["B", 5120], ["B", 4, 5120]
    pre = [["B", 4, 1], ["B", 4, 4], x, ["B", 4]]
    ids = ["B", 6]
    w = ["R", 5120]
    gate = ["B", 384]
    rows = []

    def op(group, name, inputs, outputs, kind="形状推导"):
        rows.append(dict(group=group, name=name, inputs=inputs, outputs=outputs, kind=kind))

    op("输入", "Embedding", [["B"], [129280, 5120]], [x])
    op("输入", "HC Expand", [x], [hc])
    op("Attention", "mHC Post", [x, hc, *pre[:2]], [hc], "跨层代理")
    op("Attention", "mHC Pre", [hc, [5120]], pre, "mHC 代理")
    op("Attention", "Q A", [x, [1280, 5120]], [["B", 1280]])
    op("Attention", "Q B", [["B", 1280], [32768, 1280]], [["B", 32768]])
    op("Attention", "Sparse Attn", [["B", 32768]], [["B", 32768]], "稀疏注意力输出代理")
    op("Attention", "O A", [["B", 8, 4096], [1024, 4096]], [["B", 8, 1024]])
    op("Attention", "O B", [["B", 8192], [5120, 8192]], [x])
    op("Attention", "mHC Post", [x, hc, *pre[:2]], [hc], "mHC 代理")
    op("MoE", "mHC Pre", [hc, [5120]], pre, "mHC 代理")
    op("MoE", "Gate", [x, [384, 5120]], [gate])
    op("MoE", "TopK", [gate], [ids, ids], "逻辑路由 · 索引与权重")
    op("MoE", "Dispatch", [x, ids, ids], [w, ["E"]], "模拟通信 · 收到的副本与专家计数")
    op("MoE", "GMM Up", [w, ["E", 4608, 5120], ["E"]], [["R", 4608]])
    op("MoE", "SwiGLU", [["R", 4608]], [["R", 2304]])
    op("MoE", "GMM Down", [["R", 2304], ["E", 5120, 2304], ["E"]], [w])
    op("MoE", "Combine", [w, ids, ids], [x], "模拟通信 · 回传并合并")
    op("Shared", "Shared Up", [x, [4608, 5120]], [["B", 4608]])
    op("Shared", "SwiGLU", [["B", 4608]], [["B", 2304]])
    op("Shared", "Shared Down", [["B", 2304], [5120, 2304]], [x])
    op("Shared", "Add", [x, x], [x])
    op("输出", "mHC Post", [x, hc, *pre[:2]], [hc], "mHC 代理")
    op("输出", "Collapse", [hc], [x], "均值代理")
    op("输出", "RMSNorm", [x, [5120]], [x])
    return rows


def simulate(batch, ep, rank=0):
    if ep not in EPS or not 1 <= batch <= 256:
        raise ValueError("Expected EP 8/16/32/64 and batch 1..256")
    route = routing(384, 6, ep, batch, rank)
    dims = dict(B=batch, E=384 // ep, R=sum(route["expert_tokens"]))
    rows = template()
    for row in rows:
        for field in ("inputs", "outputs"):
            row[field] = [[dims.get(v, v) for v in s] for s in row[field]]
    return dict(batch=batch, ep=ep, rank=rank, route=route, ops=rows)


def validate_graph(run):
    """Match all 40 layers against the captured FX proxy, including GMM storage."""
    case = simulate(run["tokens"], run["ep"], run["rank"])
    if run["route"] != case["route"]:
        raise ValueError("Expert route mismatch")
    ops = case["ops"]
    linear = {"Q A", "Q B", "O A", "O B", "Gate", "Shared Up", "Shared Down"}
    targets = {"Dispatch": "dispatch", "GMM Up": "grouped_mm", "SwiGLU": "swiglu",
               "GMM Down": "grouped_mm", "Combine": "combine"}
    expected = []
    for o in ops:
        op, shape = o["name"], o["outputs"][0]
        if op in linear:
            if op == "O A":
                shape = [shape[0] * shape[1], shape[2]]
            expected.append(("aten.mm.default", shape, None))
        elif op in targets:
            weight = o["inputs"][1] if op.startswith("GMM") else None
            expected.append(("model_trace." + targets[op] + ".default", shape, weight))
    actual = [(n["op"], n["output"]["shape"],
               n["inputs"][1]["tensor"]["shape"] if n["op"] == "model_trace.grouped_mm.default" else None)
              for n in run["nodes"] if n["op"] == "aten.mm.default" or n["op"].startswith("model_trace.")]
    if actual != expected * 40:
        raise ValueError("Captured operator sequence or shape mismatch")
    return len(actual)


def replay(directory):
    from model_trace.dsv41 import simulate as capture

    config = DSV41_SHAPE
    graph = capture(config, [(4, 64)], directory / "sim_trace.json", "static", graph=True)
    print("Matched proxy ops:", validate_graph(graph["runs"][0]))
    (directory / "sim_graph.json").write_text(json.dumps(graph))


def build(directory, checks=None):
    directory.mkdir(exist_ok=True, parents=True)
    verified = []
    if checks:
        for item in json.loads(checks.read_text())["results"]:
            case = simulate(item["batch"], item["ep"], item["rank"])
            up, act, down = [o for o in case["ops"] if o["group"] == "MoE"
                             and o["name"] in ("GMM Up", "SwiGLU", "GMM Down")]
            shapes = [*up["inputs"][:2], *up["outputs"], *act["outputs"],
                      down["inputs"][1], *down["outputs"]]
            if not (item["passed"] and shapes == item["shapes"]
                    and case["route"]["expert_tokens"] == item["counts"]):
                raise ValueError(f"A2 shape or route mismatch: {item}")
            verified.append([case["batch"], case["ep"], case["rank"]])
    payload = dict(ops=template(), verified=verified, eps=EPS)
    page = Path(__file__).with_name("dsv41_ep.html").read_text(encoding="utf8")
    (directory / "TraceView.html").write_text(page.replace("__DATA__", json.dumps(payload)), encoding="utf8")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="model-trace demo", description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checks", type=Path)
    parser.add_argument("--replay", action="store_true", help="Also run the vLLM text proxy in a compatible image")
    args = parser.parse_args(argv)
    build(args.output, args.checks)
    if args.replay:
        replay(args.output)


if __name__ == "__main__":
    main()
