"""Virtual EP8 transport for one A5 running POD prefill."""
from contextlib import contextmanager, nullcontext
from functools import partial
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch


def provider(stats, ep, experts, topk, capacity, transfer, *, low_latency):
    import torch
    import deep_gemm_pod as pod
    if ep != 8 or experts % ep or not 0 < topk <= experts or low_latency is not False or transfer is not None:
        raise ValueError("Expected evenly sharded EP8 prefill without EPLB or KV transfer")
    local = experts // ep
    stats["routing"] = f"local_modulo_{local}"

    def buffer(group, total, *args, **kwargs):
        if group.size() != 1 or total != experts or kwargs.get("input_dtype") != torch.int8:
            raise ValueError("Expected single-device packed A4")
        buf = pod.SymmBuffer(group, local, *args, **kwargs)
        print("POD local", buf.mma_type, buf.num_experts, flush=True)
        if buf.mma_type != "fp4xfp4":
            raise RuntimeError("Expected W4A4")
        return buf

    def kernel(out, w13, w2, buf, **kwargs):
        n = out.size(0)
        if n:
            # Fold each peer shard onto the local dummy experts.
            buf.topk_idx[:n].remainder_(local)
            stats["calls"] += 1
        return pod.fp8_fp4_mega_moe(out, w13, w2, buf, **kwargs)
    return SimpleNamespace(_C=pod._C, set_num_sms=pod.set_num_sms, SymmBuffer=buffer,
                           fp8_fp4_mega_moe=kernel)


def engram_buffer(model_cls):
    """Discover optional EDP support relative to the resolved model implementation."""
    package = import_module(model_cls.__module__).__package__
    if not package:
        return None
    name = f"{package}.engram.edp_buffer"
    try:
        return import_module(name).EngramEpdBuffer
    except ModuleNotFoundError as exc:
        if exc.name not in (f"{package}.engram", name):
            raise
        return None


@contextmanager
def transport(cfg, args):
    if not (cfg.additional_config or {}).get("enable_deepgemm_pod_w4a4"):
        yield
        return
    if args.phase != "prefill" or cfg.load_config.load_format != "dummy":
        raise ValueError("Only dummy prefill supported")
    from vllm_ascend.ops.fused_moe import pod_ep16
    from vllm.model_executor.model_loader.utils import get_model_architecture
    model_cls, _ = get_model_architecture(cfg.model_config)
    from vllm.model_executor.model_loader import dummy_loader
    import torch
    buffer = engram_buffer(model_cls)
    stats = args.scenario["pod"] = dict(
        provider="deep_gemm_pod", mma_type="fp4xfp4", calls=0, physical_ep=1,
        logical_ep=8, routing="pending", engram="dummy_edp" if buffer else "off",
    )
    original = dummy_loader.initialize_single_dummy_weight

    def initialize(param, *args, **kwargs):
        if hasattr(param, "engram_vocab_start"):
            param.view(torch.uint8).fill_(127 if "scale" in kwargs.get("name", "") else 0)
            return
        return original(param, *args, **kwargs)

    with (patch.object(pod_ep16, "load_provider", partial(provider, stats)),
          patch.object(dummy_loader, "initialize_single_dummy_weight", initialize),
          (patch.object(buffer, "__init__", init_engram) if buffer else nullcontext())):
        yield


def init_engram(self, tables, max_tokens):
    """Simulate EDP responses for zero-valued dummy tables, retain native staging."""
    import torch

    self.tables = tuple(tables)
    self.group = tables[0]._engram_dp_group
    self.max_tokens = max_tokens
    self.num_heads = tables[0].n_hash_cols
    self.hidden = tables[0].dim
    self._closed = False
    if self.group.world_size != 8 or self.hidden % 64 or any(
        t.storage_dtype != torch.float8_e4m3fn or t.dim != self.hidden
        or t.n_hash_cols != self.num_heads for t in tables
    ):
        raise ValueError("Expected uniform EP8 MXFP8 tables")

    def fetch(indices, **options):
        def receive():
            n = indices.shape[1]
            width = self.num_heads * self.hidden
            values = torch.zeros((n, width), dtype=torch.uint8, device=indices.device)
            scales = torch.full((n, width // 64), 0x7f7f, dtype=torch.int16, device=indices.device)
            return values.view(torch.float8_e4m3fn), scales
        return [receive for _ in self.tables]

    self.runtime = SimpleNamespace(fetch=fetch, destroy=lambda: None)
