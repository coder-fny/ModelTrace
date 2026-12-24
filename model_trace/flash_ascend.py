"""DSV4.1 Flash partial Ascend decoder replay with synthetic EP64 rank 0."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from model_trace.bundled import DSV41_SHAPE
from torch import nn

from model_trace.recording.dispatch import DispatchRecorder
from model_trace.graph.execution import execution_graph
from model_trace.parallel.runtime import Parallel
from model_trace.parallel.experts import ExpertReplay


def weight(*shape, dtype=torch.bfloat16):
    return nn.Parameter(torch.empty(*shape, device="npu", dtype=dtype).uniform_(-.01, .01),
                        requires_grad=False)


class Norm(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(c.hidden_size, dtype=torch.bfloat16, device="npu"))
        self.eps = c.rms_norm_eps

    def forward(self, x):
        import torch_npu
        return torch_npu.npu_rms_norm(x, self.gamma, epsilon=self.eps)[0]


class ProjectionProxy(nn.Module):
    """Run Q/O projections, bypass sparse attention by passing Q through."""
    def __init__(self, c):
        super().__init__()
        self.groups = c.o_groups
        q = c.num_attention_heads*c.head_dim
        self.qa = weight(c.q_lora_rank, c.hidden_size)
        self.qb = weight(q, c.q_lora_rank)
        self.oa = weight(c.o_lora_rank, q//c.o_groups)
        self.ob = weight(c.hidden_size, c.o_groups*c.o_lora_rank)

    def forward(self, positions, x, scaling, projected=None):
        linear = nn.functional.linear
        q = linear(linear(x, self.qa), self.qb)
        y = linear(q.view(len(q), self.groups, -1), self.oa)
        return linear(y.flatten(1), self.ob)


class Shared(nn.Module):
    def __init__(self, h, m):
        super().__init__()
        self.shared_up = weight(2*m, h)
        self.shared_down = weight(h, m)

    def forward(self, x):
        import torch_npu
        linear = nn.functional.linear
        return linear(torch_npu.npu_swiglu(linear(x, self.shared_up), dim=-1), self.shared_down)


def decoder(c, ratio=None):
    from vllm_ascend.models.deepseek_v41.model import DeepseekV41DecoderLayer
    # Bind the image's unmodified decoder forward and mHC methods without
    # allocating its global experts, attention caches or distributed runtime.
    layer = DeepseekV41DecoderLayer.__new__(DeepseekV41DecoderLayer)
    nn.Module.__init__(layer)
    layer.enable_deepgemm_mega_mhc = layer.use_sequence_parallel = False
    layer.norm_eps = c.rms_norm_eps
    layer.hc_mult, layer.hc_eps = c.hc_mult, c.hc_eps
    layer.hc_sinkhorn_iters = c.hc_sinkhorn_iters
    for side in ("attn", "ffn"):
        for key, dims in (("fn", (24, 4*c.hidden_size)), ("scale", (3,)), ("base", (24,))):
            setattr(layer, f"hc_{side}_{key}", weight(*dims, dtype=torch.float32))
    layer.input_layernorm = Norm(c)
    layer.post_attention_layernorm = Norm(c)
    if ratio is None:
        layer.self_attn = ProjectionProxy(c)
    else:
        from model_trace.legacy.flash_sparse import SparseAttention
        layer.self_attn = SparseAttention(c, ratio)
    h, m = c.hidden_size, c.moe_intermediate_size
    gate = nn.Linear(h, c.n_routed_experts, bias=False, device="npu", dtype=torch.bfloat16)
    gate.weight.uniform_(-.01, .01)
    layer.mlp = ExpertReplay(gate, Shared(h, m), h, m, c.num_experts_per_tok,
                             [0]*(c.n_routed_experts//c.parallel.ep), torch.bfloat16)
    return layer


class Stack(nn.Module):
    def __init__(self, c, depth, sparse=False):
        super().__init__()
        self.sparse = sparse
        self.layers = nn.ModuleList(decoder(c, c.compress_ratios[i] if sparse else None)
                                    for i in range(depth))

    def forward(self, pos, x):
        mix = None
        for layer in self.layers:
            x, mix = layer(pos, x, mix)
        return x


def capture(model, c, n, dest, context=128):
    import torch_npu
    dest.mkdir(parents=True, exist_ok=False)
    scenario = c.parallel.scenario(n, context, c.n_routed_experts, c.num_experts_per_tok)
    route = scenario["route"]
    counts = torch.tensor(route["expert_tokens"], dtype=torch.int64, device="npu")
    for layer in model.layers:
        layer.mlp.counts = counts
    if model.sparse:
        from model_trace.legacy.flash_sparse import metadata, check_cache, verify, triton_calls
        plans = {r: metadata(n, context, r) for r in set(c.compress_ratios[:len(model.layers)])}
        for layer in model.layers:
            a = layer.self_attn
            a.context = context
            a.prepare(plans[a.ratio])
    pos = torch.full((n,), context, device="npu", dtype=torch.long)
    x = torch.randn(n, 4, 5120, device="npu", dtype=torch.bfloat16)
    ref = model(pos, x)
    torch.npu.synchronize()
    if model.sparse:
        for layer in model.layers:
            for _, rows in check_cache(layer.self_attn):
                rows.zero_()
    rec = DispatchRecorder(model)
    prof = torch_npu.profiler
    with prof.profile(activities=[prof.ProfilerActivity.CPU, prof.ProfilerActivity.NPU],
                      schedule=prof.schedule(wait=0, warmup=0, active=1, repeat=1),
                      record_shapes=True) as pr:
        with (triton_calls() if model.sparse else nullcontext()), rec.layers(model.layers), rec:
            out = model(pos, x)
        torch.npu.synchronize()
    torch.testing.assert_close(out, ref, rtol=0, atol=0)
    if out.shape != x.shape or not torch.isfinite(out).all().item():
        raise RuntimeError("Invalid decoder result")
    checks = [verify(layer.self_attn) for layer in model.layers] if model.sparse else []
    pr.export_chrome_trace(str((dest / "trace.json").resolve()))
    for node in rec.graph_nodes:
        if node["kind"] != "call_function":
            continue
        node["origin"] = "partial_text_proxy"
        if model.sparse and ("sparse_flash_mla" in node["op"] or "lightning_indexer" in node["op"]):
            r = model.layers[node["layer"]].self_attn.ratio
            node["op_context"] = dict(phase="decode", q_lens=[1]*n, kv_lens=[context+1]*n,
                compressed_lens=[(context+1)//r]*n if r else [], block_size=128,
                window=128, ratio=r, source="synthetic_paged_cache", index_topk=512 if r else 0)
        if "grouped_matmul" in node["op"]:
            node["op_context"] = dict(group_rows=route["expert_tokens"], weight_axes="GKN",
                grouping="rows_per_local_expert", source="simulated")
    run = dict(scenario, cache_checks=checks, nodes=rec.graph_nodes, reference_equal=True, output_shape=list(out.shape))
    import vllm
    info = dict(dtype="BF16", vllm=vllm.__version__,
                flash_replay=True, model=f"DSV4.1 Flash · EP{c.parallel.ep} rank {c.parallel.rank} · partial", device=torch.npu.get_device_name(0),
                torch=str(torch.__version__), torch_npu=str(torch_npu.__version__),
                depth=len(model.layers), weights="random", backend="vLLM Ascend",
                scope="Ascend decoder forward, Q/O projections only, balanced repeated local input and mean combine. No sparse attention, KV, Engram or HCCL.")
    if model.sparse:
        info.update(sparse=True, scope="Native Ascend sparse kernels, synthetic history, independent KV sources, local EP simulation. No Engram or HCCL.")
    graph = execution_graph(rec.schemas, config=c, runs=[run], capture_method="torch_dispatch", **info)
    (dest / "execution_graph.json").write_text(json.dumps(graph, allow_nan=False))
    (dest / "dispatch.json").write_text(json.dumps(dict(info, tokens=n, context=context, nodes=rec.nodes())))
    from model_trace.trace_view import build
    build(dest)
    print(n, len(rec.records), list(out.shape), flush=True)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--depth", type=int, choices=range(1, 41), default=1)
    parser.add_argument("--tokens", type=int, nargs="+", default=[4])
    parser.add_argument("--sparse", action="store_true")
    parser.add_argument("--context", type=int)
    args = parser.parse_args()
    if args.context is None:
        args.context = 129 if args.sparse else 128
    if args.sparse and not (1 <= args.context <= 2047 and args.context % 2):
        parser.error("C2 publication requires an odd decode position in 1..2047")
    if any(not 1 <= n <= 64 for n in args.tokens):
        parser.error("Expected batch sizes from 1 to 64")
    cfg = DSV41_SHAPE
    args.parallel = Parallel(dp=64, ep=64)
    replay(args, json.loads(cfg.read_text())["text_config"], args.tokens)


@torch.no_grad()
def replay(args, config, tokens, direct=False):
    c = SimpleNamespace(**config, parallel=args.parallel)
    if (c.hidden_size, c.q_lora_rank, c.head_dim, c.num_attention_heads, c.o_groups,
            c.o_lora_rank, c.hc_mult, c.num_experts_per_tok) != (5120,1280,512,64,8,1024,4,6):
        raise ValueError("Unsupported Flash projection geometry")
    args.parallel.scenario(tokens[0], args.context, c.n_routed_experts, c.num_experts_per_tok)
    import torch_npu
    from vllm_ascend.utils import bootstrap_custom_op_env
    bootstrap_custom_op_env(include_vendor_lib=True)
    torch.npu.set_device(0)
    torch.manual_seed(42)
    from vllm_ascend.utils import adapt_patch
    adapt_patch()
    import vllm_ascend.vllm_ascend_C
    model = Stack(c, args.depth, args.sparse).eval()
    for n in tokens:
        capture(model, c, n, args.output if direct else args.output / f"b{n}", args.context)


if __name__ == "__main__":
    main()
