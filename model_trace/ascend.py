"""Ascend eager decode for vLLM decoders with standard paged attention."""
from model_trace.parallel.runtime import Pages, Parallel
from contextlib import nullcontext
from unittest.mock import patch
import argparse
import json
import os
import tempfile
from pathlib import Path


def decode_metadata(model, cfg, n, context):
    import torch
    from vllm_ascend.attention.attention_v1 import AscendAttentionState, AscendMetadata

    hf = cfg.model_config.hf_text_config
    block = cfg.cache_config.block_size
    plan = Pages(n, context+1, block)
    table, coords = plan.mapping("npu")
    slots = coords[:,0]*block + coords[:,1]
    lens = torch.full((n,), context + 1, dtype=torch.int32)
    meta = AscendMetadata(
        attn_state=AscendAttentionState.DecodeOnly, num_actual_tokens=n,
        num_decode_tokens=n, num_decodes=n, seq_lens=lens, seq_lens_cpu=lens.cpu(),
        seq_lens_list=[context + 1] * n, actual_seq_lengths_q=list(range(1, n + 1)),
        query_start_loc=torch.arange(n + 1, dtype=torch.int32), max_query_len=1,
        block_tables=table, slot_mapping=slots)
    metadata = {}
    for layer in model.model.layers:
        attn = layer.self_attn.attn
        attn.kv_cache = plan.allocate(attn.impl.num_kv_heads, attn.impl.head_size,
                                      planes=2, device="npu", dtype=cfg.model_config.dtype)
        metadata[attn.layer_name] = meta
    return metadata


def measure(model, cfg, args):
    import torch
    import torch_npu
    from vllm_ascend.ascend_forward_context import set_ascend_forward_context
    from model_trace.recording.dispatch import DispatchRecorder

    n = args.tokens
    x = torch.arange(n, dtype=torch.long)
    pos = torch.full_like(x, args.context)
    metadata = decode_metadata(model, cfg, n, args.context)
    layers = model.model.layers
    with set_ascend_forward_context(attn_metadata=metadata, vllm_config=cfg, num_tokens=n,
                                    skip_compiled=True, model_instance=model):
        ref = model(x, pos).clone()
        for layer in layers:
            layer.self_attn.attn.kv_cache.zero_()
        torch.npu.synchronize()
        recorder = DispatchRecorder(model)
        prof = torch_npu.profiler
        with prof.profile(activities=[prof.ProfilerActivity.CPU, prof.ProfilerActivity.NPU],
                          schedule=prof.schedule(wait=0, warmup=0, active=1, repeat=1),
                          record_shapes=True) as pr:
            with recorder.layers(layers), recorder:
                out = model(x, pos)
            torch.npu.synchronize()
        pr.export_chrome_trace(str((args.output / "trace.json").resolve()))
    kv = [torch.count_nonzero(layer.self_attn.attn.kv_cache).item() for layer in layers]
    torch.testing.assert_close(out, ref, rtol=0, atol=0)
    expected = (n, cfg.model_config.hf_text_config.hidden_size)
    if tuple(out.shape) != expected or not torch.isfinite(out).all().item() or not all(kv):
        raise RuntimeError(f"Decode validation failed: shape={out.shape}, KV nonzeros={kv}")
    hf = cfg.model_config.hf_text_config
    for node in recorder.graph_nodes:
        if node["op"] != "vllm.unified_attention_with_output.default":
            continue
        attn = layers[node["layer"]].self_attn.attn
        meta = metadata[attn.layer_name]
        lengths = meta.actual_seq_lengths_q
        node["op_context"] = dict(
            phase="decode", source="AscendMetadata", q_layout="TND", kv_layout="TND",
            q_lens=[b-a for a, b in zip([0]+lengths, lengths)], kv_lens=meta.seq_lens_list,
            num_heads=hf.num_attention_heads, num_kv_heads=hf.num_key_value_heads,
            head_dim=attn.impl.head_size, scale=attn.impl.scale,
            causal=meta.causal, sliding_window=attn.impl.sliding_window,
            block_size=cfg.cache_config.block_size, block_table=meta.block_tables.cpu().tolist(),
            slot_mapping=meta.slot_mapping.cpu().tolist(), cache_shape=list(attn.kv_cache.shape),
            cache_layout="2,blocks,block_size,kv_heads,head_dim", cache_update="implicit")
    from model_trace.graph.execution import execution_graph
    graph = execution_graph(recorder.schemas, config=hf, capture_method="torch_dispatch",
        runs=[dict(args.scenario, nodes=recorder.graph_nodes)])
    if args.moe:
        for node in recorder.graph_nodes:
            if ".experts" in node.get("module", ""):
                node["origin"] = "synthetic_ep"
            if "grouped_matmul" in node["op"]:
                node["op_context"] = dict(group_rows=args.scenario["route"]["expert_tokens"],
                                          weight_axes="GKN", source="simulated")
    return dict(graph=graph, nodes=recorder.nodes(), output_shape=list(out.shape), reference_equal=True,
                kv_nonzero=kv, attention=type(layers[0].self_attn.attn.impl).__name__)


def run(args):
    import torch
    import torch_npu
    import vllm
    from vllm.config import set_current_vllm_config
    from vllm.distributed import init_distributed_environment, initialize_model_parallel
    from vllm.distributed.parallel_state import destroy_model_parallel, destroy_distributed_environment
    from vllm.engine.arg_utils import EngineArgs
    from vllm.model_executor.model_loader.utils import get_model_architecture
    from vllm.utils.torch_utils import set_default_torch_dtype

    torch.npu.set_device(0)
    torch.manual_seed(42)
    cfg = EngineArgs(model=str(args.model.resolve()), dtype="float16", skip_tokenizer_init=True,
                     enforce_eager=True, enable_prefix_caching=False).create_engine_config()
    if cfg.device_config.device_type != "npu":
        raise RuntimeError("Expected the vLLM Ascend plugin on NPU")
    from vllm_ascend.utils import adapt_patch, register_ascend_customop
    from vllm_ascend import ops
    from vllm_ascend.ascend_config import init_ascend_config
    from vllm_ascend.distributed.parallel_state import (
        init_ascend_model_parallel, destroy_ascend_model_parallel)
    from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

    adapt_patch()
    ops.register_dummy_fusion_op()
    register_ascend_customop(cfg)
    init_ascend_config(cfg)
    cls, _ = get_model_architecture(cfg.model_config)
    with tempfile.TemporaryDirectory() as d, set_current_vllm_config(cfg):
        init_distributed_environment(world_size=1, rank=0, local_rank=0,
            distributed_init_method=Path(d, "store").as_uri(), backend="hccl")
        try:
            initialize_model_parallel(1, 1, backend="hccl")
            init_ascend_model_parallel(cfg.parallel_config)
            init_device_properties_triton()
            with torch.no_grad(), set_default_torch_dtype(cfg.model_config.dtype), torch.device("npu"):
                adapter = nullcontext()
                if args.moe:
                    from model_trace.parallel.experts import qwen_factory
                    from vllm.model_executor.models import qwen3_moe
                    adapter = patch.object(qwen3_moe, "FusedMoEFactory", qwen_factory(args.scenario))
                with adapter:
                    model = cls(vllm_config=cfg).eval()
                for p in model.parameters():
                    p.uniform_(-0.01, 0.01)
                data = measure(model, cfg, args)
        finally:
            destroy_ascend_model_parallel()
            destroy_model_parallel()
            destroy_distributed_environment()
    return dict(model=cls.__name__, tokens=args.tokens, context=args.context,
                device=torch.npu.get_device_name(0), torch=str(torch.__version__),
                torch_npu=str(torch_npu.__version__), vllm=vllm.__version__,
                backend="vLLM Ascend", dtype="float16", weights="random", history="zero KV",
                **data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("examples/demo-qwen2"))
    parser.add_argument("--tokens", type=int, default=4)
    parser.add_argument("--context", type=int, default=128)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads((args.model / "config.json").read_text())
    if (config.get("architectures") != ["Qwen2ForCausalLM"] or
            [config.get(k) for k in ("hidden_size", "num_attention_heads", "num_key_value_heads",
                                     "num_hidden_layers", "intermediate_size", "vocab_size")]
            != [256, 4, 2, 2, 512, 256]):
        parser.error("This real allocation path supports the demo-qwen2 dimensions only")
    if not 1 <= args.tokens <= 64 or not 0 <= args.context < min(512, config["max_position_embeddings"]):
        parser.error("Expected 1..64 sequences and a valid context below 512")
    args.moe = False
    args.scenario = Parallel().scenario(args.tokens, args.context)
    export(args)


def export(args):
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error("Choose an empty output directory")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    data = run(args)
    graph = data.pop("graph")
    graph.update({k: v for k, v in data.items() if k not in ("nodes", "tokens", "context")})
    (args.output / "execution_graph.json").write_text(json.dumps(graph, indent=2, allow_nan=False))
    (args.output / "dispatch.json").write_text(json.dumps(data, indent=2))
    from model_trace.trace_view import build
    build(args.output)


if __name__ == "__main__":
    main()
