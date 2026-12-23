"""DeepSeek V4.1 Flash: run vLLM text/decoder control flow with shape-only leaves."""
import argparse
import json
from model_trace.timeline import write_trace
from contextlib import ExitStack, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
from model_trace.execution import execution_graph
import vllm
from torch import nn
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.profiler import record_function
from vllm.models.deepseek_v41.nvidia import model as ds

from model_trace.trace import HERE, profile_forward, routing, capture_forward

CONFIG = HERE.parent / "msmodeling/tests/assets/model_config/deepseek_v41_flash/config.json"


def pre(r, *args, **kwargs):
    with record_function("sim::mhc_pre_norm"):
        n, m, h = r.shape
        return (r.new_empty(n, m, 1), r.new_empty(n, m, m),
                r.new_empty(n, h), r.new_empty(n, m))


def post(x, r, *args):
    with record_function("sim::mhc_post"):
        return r.new_empty(r.shape)


def shifted(x, r, *args, **kwargs):
    r = post(x, r)
    return (r, *pre(r), None)


def linear(x, out):
    return nn.functional.linear(x, x.new_empty(out, x.shape[-1]))


def attention(c, i, pos, x, _):
    with record_function(f"sim::attention layer={i} compression={c.compress_ratios[i]}"):
        q = linear(x, c.q_lora_rank)
        q = linear(q, c.num_attention_heads * c.head_dim)
        with record_function("sim::sparse_attention_output"):
            y = torch.empty_like(q)
        grouped = y.view(len(y), c.o_groups, -1)
        projected = linear(grouped, c.o_lora_rank)
        return linear(projected.flatten(1), c.hidden_size)


def moe(c, route, x, *_):
    with record_function("sim::MoE"):
        gate = linear(x, c.n_routed_experts)
        op = torch.ops.model_trace
        rows = sum(route["expert_tokens"])
        e, h, m = len(route["expert_tokens"]), c.hidden_size, c.moe_intermediate_size
        y = op.dispatch(x, gate, rows)
        y = op.swiglu(op.grouped_mm(y, x.new_empty(e, 2*m, h)))
        y = op.combine(op.grouped_mm(y, x.new_empty(e, h, m)), gate)
        with record_function("sim::shared_expert"):
            shared = linear(op.swiglu(linear(x, 2*m)), h)
        return y + shared


def layer(c, i, route):
    # Supply the state consumed by the original decoder's eager forward only.
    norm = NS(weight=torch.empty(c.hidden_size), variance_epsilon=c.rms_norm_eps)
    state = NS(**vars(c), attn_norm=norm, ffn_norm=norm, ampere_mhc=False,
               mhc_stream=None, fuse_mhc_all_reduce=False, use_sequence_parallel=False,
               engram=None, hc_post_alpha=2., hc_attn_fn_broadcast=True,
               attn=lambda *a: attention(c, i, *a), ffn=lambda *a: moe(c, route, *a))
    for side in ("attn", "ffn"):
        for field in ("fn", "scale", "base", "boundary_weight"):
            setattr(state, f"hc_{side}_{field}", None)

    def forward(*a, **kw):
        annotate = getattr(torch.fx.traceback, "annotate", lambda meta: nullcontext())
        with record_function(f"decoder.layer.{i:02d}"), annotate({"model_trace_path": f"layers.{i}"}):
            return ds.DeepseekV4DecoderLayer.forward(state, *a, **kw)
    return forward


class Text(nn.Module):
    _run_layers = ds.DeepseekV4Model._run_layers
    _mega_gate_metadata = ds.DeepseekV4Model._mega_gate_metadata
    _collapse = ds.DeepseekV4Model._collapse
    embed_input_ids = ds.DeepseekV4Model.embed_input_ids
    use_sequence_parallel = use_mega_gate = use_native_mega_moe = fuse_mhc_all_reduce = False
    engram_hash = decoder_replay_layers = _mtp_hidden_buffer = None
    aux_hidden_state_layers = ()
    parallel_config = NS(prefill_context_parallel_size=1)
    start_layer = 0

    def __init__(self, c, route):
        super().__init__()
        self.end_layer = self.decoder_replay_start = c.num_hidden_layers
        self.embed_tokens = nn.Embedding(c.vocab_size, c.hidden_size, dtype=torch.bfloat16)
        self.embed_tokens.reduce_results = True
        self.norm = nn.RMSNorm(c.hidden_size, eps=c.rms_norm_eps, dtype=torch.bfloat16)
        self.layers = [layer(c, i, route) for i in range(c.num_hidden_layers)]

    def forward(self, ids, pos):
        return ds.DeepseekV4Model.forward(self, ids, pos, None)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timing", choices=["static", "cpu"], default="static")
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()
    output = Path.cwd() / ("dsv41.trace.json" if args.timing == "static" else "dsv41.trace.cpu.json")
    simulate(args.config, [(4, 8), (4, 64), (64, 8), (64, 64)], output, args.timing)


def simulate(config, cases, output, timing, rank=0, context=128, graph=False):
    c = NS(**json.loads(config.read_text())["text_config"])
    schemas = {}
    runs = []
    events = []
    with TemporaryDirectory() as tmp, ExitStack() as stack:
        overrides = dict(get_pp_group=lambda: NS(is_first_rank=True, is_last_rank=True),
                         hc_expand=lambda x, m: x[:, None, :].expand(-1, m, -1),
                         mhc_pre_delayed_tilelang=pre, mhc_shifted_post_pre=shifted,
                         mhc_post_tilelang=post, hc_collapse_triton=lambda r, mix: r.mean(1))
        for name, fn in overrides.items():
            stack.enter_context(patch.object(ds, name, fn))
        stack.enter_context(torch.no_grad())
        stack.enter_context(FakeTensorMode(allow_fallback_kernels=False))
        for pid, (n, ep) in enumerate(cases, 1):
            route = routing(c.n_routed_experts, c.num_experts_per_tok, ep, n, rank)
            model = Text(c, route)
            ids = torch.empty(n, dtype=torch.long)
            pos = torch.full((n,), context, dtype=torch.long)
            run = dict(tokens=n, ep=ep, dp=ep, rank=rank, global_batch=n*ep, context=context)
            if graph:
                nodes = capture_forward(model, ids, pos, schema_table=schemas)
                for node in nodes:
                    node.pop("source", None)
                    node["origin"] = "partial_text_proxy"
                runs.append(dict(run, nodes=nodes, route=route))
            captured = list(profile_forward(model, ids, pos, run, pid, Path(tmp, "cpu.json")))
            layers = [e["name"] for e in captured if e["name"].startswith("decoder.layer.")]
            assert layers == [f"decoder.layer.{i:02d}" for i in range(c.num_hidden_layers)]
            for e in captured:
                if e["name"].startswith("CPU FakeTensor"):
                    e["name"] = "DSV4.1 simulated leaves | " + e["name"]
                    e["args"]["expert_tokens"] = route["expert_tokens"]
            print(run, len(captured), flush=True)
            events.extend(captured)
    profile = dict(traceEvents=events, model="DeepSeek-V4.1-Flash",
        vllm=vllm.__version__, displayTimeUnit="ms",
        scope="CPU FakeTensor, vLLM text and decoder control flow. Shape proxies for attention, mHC and MoE. No Engram, quantization, vision, MTP or device timing.")
    write_trace(output, profile, timing)
    return execution_graph(schemas, config=c, model=profile["model"], scope=profile["scope"], runs=runs,
                adaptation="partial_text_proxy", vllm=vllm.__version__, torch=torch.__version__)


if __name__ == "__main__":
    main()
