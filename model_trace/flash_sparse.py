"""Ascend DSV4.1 single-token sparse replay. Import after Ascend initialization."""
from types import SimpleNamespace as NS

import torch
from torch import nn
import torch_npu
from vllm_ascend.attention.dsa_v41 import AscendDSAV41Impl, DeepseekV41LayerMetadata
from vllm_ascend.models.deepseek_v41.compressor import DeepseekV41Compressor
from vllm_ascend.models.deepseek_v41.indexer import DeepseekV41Indexer
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

BLOCK = 128
TOPK = 512
WIDTH = 512
INDEX_HEADS = 32
INDEX_DIM = 128
ROPE = 64


def linear(i, o, dtype=torch.bfloat16):
    m = nn.Linear(i, o, bias=False, device="npu", dtype=dtype)
    nn.init.uniform_(m.weight, -.01, .01)
    return m


class RMS(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width, device="npu", dtype=torch.bfloat16))

    def forward(self, x):
        return torch_npu.npu_rms_norm(x, self.weight, epsilon=1e-6)[0]


def ints(seq):
    return torch.tensor(seq, dtype=torch.int32, device="npu")


def rotary(n, pos):
    angles = pos * 10000. ** (-torch.arange(0, ROPE, 2).float() / ROPE)
    return tuple(v.repeat_interleave(2).repeat(n, 1).view(n, 1, 1, ROPE).to(
        device="npu", dtype=torch.bfloat16) for v in (angles.cos(), angles.sin()))


def page_table(n, length):
    pages = (length + BLOCK - 1) // BLOCK
    table = ints(list(range(n*pages))).view(n, pages)
    slots = ints([[i*pages+pages-1, (length-1) % BLOCK] for i in range(n)])
    return table, slots


def metadata(n, pos, r):
    """Build native device planning tensors separately from the measured decode."""
    size = pos + 1
    if r == 2 and size % 2:
        raise ValueError("Capture on the second C2 token to exercise cache publication")
    cu = ints(list(range(n+1)))
    lens = ints([size]*n)
    table, slots = page_table(n, size)
    cos, sin = rotary(n, pos)
    swa = NS(num_actual_tokens=n, num_reqs=n, positions=ints([pos]*n), block_table=table,
             slot_mapping=slots, query_start_loc=cu, seq_lens=lens, ori_sparse_indices=None,
             ori_topk_length=None, ori_mask_mode=4, ori_win_left=127, ori_win_right=0,
             replay_block_table=None, cos={"q": cos}, sin={"q": sin})
    comp = index = long = residual = compressed = None
    op = torch.ops._C_ascend
    if r:
        length = size // r
        compressed = ints([length]*n)
        residual = ints([size%2]*n) if r == 2 else None
        table, slots = page_table(n, length)
        long = NS(num_reqs=n, block_table=table, slot_mapping=slots, cache_seq_lens=compressed,
                  cmp_residual=residual, max_query_len=1, max_cache_seq_len=length, query_start_loc=cu)
        long.qli_metadata = op.npu_quant_lightning_indexer_v2_metadata(
            INDEX_HEADS, 1, INDEX_DIM, TOPK, 2, batch_size=n, max_seqlen_k=length,
            cu_seqlens_q=cu, seqused_k=compressed, cmp_residual_k=residual, max_seqlen_q=1,
            layout_q="TND", layout_k="PA_BBND", mask_mode=3, cmp_ratio=r)
        state = None
        if r == 2:
            start = list(range(n))
            ring = ints([[pos]*n, [1]*n, start, start, list(range(1, n+1))])
            cc, ss = rotary(n, pos-1)
            state = NS(c2_metadata_group_id=None, max_query_len=1, c2_ring_metadata=ring,
                       c2_source_cos=cc, c2_source_sin=ss)
        comp = NS(cache=long, state=state)
        index = NS(cache=long)
    plan = long if r else swa
    plan.smla_metadata = op.npu_sparse_flash_mla_metadata(
        64, 1, WIDTH, batch_size=n, max_seqlen_q=1, max_seqlen_ori_kv=size,
        max_seqlen_cmp_kv=size//r if r else 0, ori_topk=0, cmp_topk=TOPK if r else 0,
        has_ori_kv=True, has_cmp_kv=bool(r), cu_seqlens_q=cu, seqused_ori_kv=lens,
        seqused_cmp_kv=compressed, cmp_residual_kv=residual, cmp_ratio=r,
        ori_mask_mode=4, cmp_mask_mode=3 if r else 0, ori_win_left=127, ori_win_right=0,
        layout_q="TND", layout_kv="PA_BBND")
    return DeepseekV41LayerMetadata(long, swa, comp, index)


def indexer(r):
    idx = DeepseekV41Indexer.__new__(DeepseekV41Indexer)
    nn.Module.__init__(idx)
    idx.n_heads, idx.width, idx.rope_width = INDEX_HEADS, INDEX_DIM, ROPE
    idx.packed_cache_ops = idx.fused_prologue_qw = None
    idx.owns_k = True
    idx.index_topk, idx.compress_ratio = TOPK, r
    idx.weights_scale = (INDEX_HEADS * INDEX_DIM)**-.5
    idx.wk, idx.k_norm = linear(WIDTH, INDEX_DIM), RMS(INDEX_DIM)
    idx.wq_b = linear(1280, INDEX_HEADS*INDEX_DIM)
    idx.weights_proj = linear(5120, INDEX_HEADS)
    return idx


class SparseAttention(nn.Module):
    def __init__(self, c, ratio):
        super().__init__()
        init_device_properties_triton()
        self.ratio = ratio
        self.head_dim, self.nope_head_dim = WIDTH, WIDTH - ROPE
        self.packed_cache_ops = None
        self.rotary_emb = NS(layername="q")
        self.wq_a, self.q_norm = linear(5120, 1280), RMS(1280)
        self.wq_b = linear(1280, 64*WIDTH)
        self.wkv, self.kv_norm = linear(5120, WIDTH), RMS(WIDTH)
        self.oa, self.ob = linear(4096, 1024), linear(8192, 5120)
        self.attn_sink = nn.Parameter(torch.zeros(64, dtype=torch.float32, device="npu"))
        self.softmax_scale = WIDTH**-.5
        impl = AscendDSAV41Impl.__new__(AscendDSAV41Impl)
        impl.role = NS(has_long_context=bool(ratio), is_index_source=bool(ratio),
                       is_kv_source=bool(ratio), compress_ratio=ratio)
        impl.topology = NS(index_topk=TOPK)
        impl.multistream_dsv4_dsa_overlap = False
        self.impl = impl
        if ratio:
            self.indexer = indexer(ratio)
            compressor = DeepseekV41Compressor.__new__(DeepseekV41Compressor)
            nn.Module.__init__(compressor)
            compressor.ratio, compressor.width = ratio, WIDTH
            compressor.wkv = linear(5120, WIDTH, torch.float32 if ratio == 2 else torch.bfloat16)
            compressor.norm = RMS(WIDTH)
            if ratio == 2:
                compressor.wgate = linear(5120, WIDTH, torch.float32)
                compressor.packed_c2_weight = None
                compressor.c2_rows = ()
                compressor.prepare_ring_compressor(1, "npu")
            self.compressor = compressor

    def prepare(self, meta):
        self.meta = meta
        n = meta.swa.num_reqs
        def cache(table, d, dtype=torch.bfloat16):
            shape = (table.numel(), BLOCK, 1, d)
            if dtype == torch.int8:
                return torch.randint(-32, 33, shape, device="npu", dtype=dtype)
            return torch.empty(shape, device="npu", dtype=dtype).uniform_(-.1, .1)
        self.swa = cache(meta.swa.block_table, WIDTH)
        self.dsa_attn = NS(swa_cache_layer=NS(kv_cache=self.swa))
        self.long_kv_cache = NS(kv_cache=None)
        if self.ratio:
            table = meta.attention.block_table
            self.long_kv_cache.kv_cache = cache(table, WIDTH)
            key = cache(table, INDEX_DIM, torch.int8)
            scale = cache(table, 1, torch.float16).abs_()
            self.indexer.k_cache = NS(kv_cache=(key, scale))
            if self.ratio == 2:
                from vllm_ascend.models.deepseek_v41.cache_config import STATE_RING_ROWS
                self.compressor.state_cache = NS(kv_cache=torch.randn(
                    n+1, STATE_RING_ROWS, 1, 2*WIDTH, device="npu", dtype=torch.float32))
                self.compressor._ring_pooled = torch.empty(n, WIDTH, dtype=torch.bfloat16, device="npu")

    def forward(self, positions, x, scaling, projected=None):
        meta, impl = self.meta, self.impl
        q, prepared = impl._preprocess(self, x, meta, meta)
        selected = None
        if self.ratio:
            if prepared.quantize_done is not None:
                torch.npu.current_stream().wait_event(prepared.quantize_done)
            selected, _ = self.indexer.select_projected(
                prepared.query, prepared.weights, positions, self.indexer.k_cache.kv_cache,
                meta.attention, is_candidate_source=False, uses_candidate_filter=False,
                candidate_topk_blocks=16, candidate_block_size=64, candidates=None,
                quantized_query=prepared.quantized_query, query_scale=prepared.query_scale)
        y = impl._forward_attention(self, q, meta, selected, source_cache=self.long_kv_cache.kv_cache)
        self.selected = selected
        self.result = y
        impl._apply_rotary(self, y, *meta.rope("q", len(x)), inverse=True)
        return self.ob(self.oa(y.view(len(x), 8, 4096)).flatten(1))


def check_cache(a):
    """Check all active rows after they were cleared between reference and capture."""
    def active(data, meta):
        rows = data.flatten(0, 1).view(meta.num_reqs, -1, data.shape[-1])
        return rows[:, (meta.max_cache_seq_len if hasattr(meta, "max_cache_seq_len")
                        else a.context+1)-1]

    planes = [("swa", active(a.swa, a.meta.swa))]
    if a.ratio:
        for label, plane in zip(("long_kv", "index_k", "scale"),
                                (a.long_kv_cache.kv_cache, *a.indexer.k_cache.kv_cache)):
            planes.append((label, active(plane, a.meta.attention)))
        if a.ratio == 2:
            ring = a.compressor.state_cache.kv_cache
            planes.append(("ring", ring[1:, a.context % ring.shape[1], 0]))
    return planes


def verify(a):
    checks = {}
    for name, rows in check_cache(a):
        if not torch.isfinite(rows.float()).all().item() or not rows.float().abs().amax(-1).gt(0).all().item():
            raise RuntimeError(f"Missing {name} update")
        checks[name] = len(rows)
    if a.ratio:
        valid = min(TOPK, (a.context+1)//a.ratio)
        for row in a.selected.cpu().tolist():
            if (row[:valid] != sorted(set(row[:valid])) or row[0] < 0 or
                    row[valid-1] >= (a.context+1)//a.ratio or any(i != -1 for i in row[valid:])):
                raise RuntimeError(f"Invalid C{a.ratio} index row: {row[:8]}, tail {row[valid-4:valid+2]}")
        checks["valid_indices"] = valid
    return checks


def triton_calls():
    """Expose otherwise invisible Triton launches at the dispatcher boundary."""
    from contextlib import ExitStack
    from unittest.mock import patch
    from vllm_ascend.models.deepseek_v41 import indexer as idx
    from vllm_ascend.ops.triton.compressor import compressor_triton as comp

    stack = ExitStack()
    lib = torch.library.Library("flash_trace", "DEF")
    ops = torch.ops.flash_trace
    pool = comp.compressor_from_projected
    lib.define("pool(Tensor kv, Tensor score, Tensor(a!) ring, Tensor meta, Tensor(b!) out, int length, int cores) -> ()")
    def launch(kv, score, ring, meta, out, length, cores):
        pool(kv, score, ring, meta, out, max_query_len=length, num_cores=cores,
             prev_rows=None, prev_row_indices=None)
    lib.impl("pool", launch, "CompositeExplicitAutograd")
    def wrapped(kv, score, ring, meta, out, *, max_query_len, num_cores, prev_rows, prev_row_indices):
        assert prev_rows is None and prev_row_indices is None
        ops.pool(kv, score, ring, meta, out, max_query_len, num_cores)
        return out
    lib.define("quantize_query(Tensor x) -> (Tensor, Tensor)")
    lib.impl("quantize_query", idx.quantize_indexer_query, "CompositeExplicitAutograd")
    lib.define("sort_indices(Tensor x, Tensor pos, int ratio) -> Tensor")
    lib.impl("sort_indices", idx.prepare_indexer_indices, "CompositeExplicitAutograd")
    def sort(x, pos, ratio, *, indices_output, lengths_output):
        assert indices_output is None and lengths_output is None
        return ops.sort_indices(x, pos, ratio)
    stack.callback(lambda: lib)
    stack.enter_context(patch.object(comp, "compressor_from_projected", wrapped))
    stack.enter_context(patch.object(idx, "quantize_indexer_query", ops.quantize_query))
    stack.enter_context(patch.object(idx, "prepare_indexer_indices", sort))
    return stack
