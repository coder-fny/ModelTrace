"""Logical communication boundaries for single-rank captures."""
from functools import lru_cache

COLLECTIVES = {"vllm.all_gather.default": "AllGather",
               "vllm.reduce_scatter.default": "ReduceScatter",
               "vllm.all_reduce.default": "AllReduce",
               "vllm.ascend_sp_reduce_scatter_impl.default": "ReduceScatter"}
DISPATCH = "npu.npu_moe_distribute_dispatch_v2.default"
COMBINE = "npu.npu_moe_distribute_combine_v2.default"
MC2 = {DISPATCH: "MoeDistributeDispatchV2", COMBINE: "MoeDistributeCombineV2"}


def annotate(node, run):
    op = node["op"]
    if op in MC2:
        group = "ep"
        label = MC2[op]
    elif op in COLLECTIVES:
        label = COLLECTIVES[op]
        names = [v for v in node["call"]["args"] if isinstance(v, str)]
        group = next((g for g in ("dp", "ep", "dcp", "tp")
                      if any(s.startswith("model_trace_" + g) for s in names)), None)
        if group is None:
            if op != "vllm.ascend_sp_reduce_scatter_impl.default" or run["tp"] == 1:
                return
            group = "tp"
    else:
        return
    key = "cp" if group == "dcp" else group
    rank = run["rank" if group == "dp" else key + "_rank"]
    assumption = "native_round_robin_peers" if op in MC2 and run["enable_force_eplb"] else "symmetric_replicas"
    node["op_context"] = dict(source="simulated", group=group, world_size=run[key], rank=rank,
                              collective=label, assumption=assumption)


@lru_cache(maxsize=8)
def _peer_ids(rows, k, experts, world):
    # Use the installed Ascend policy for virtual peers too. Local IDs are
    # always taken from the actual native router call.
    import torch
    from vllm_ascend.ops.fused_moe.force_eplb import _build_round_robin_topk
    return torch.stack([_build_round_robin_topk(num_tokens=rows, top_k=k,
        num_logical_experts=experts, ep_size=world, ep_rank=r,
        device=torch.device("cpu"), dtype=torch.int64) for r in range(world)])


class MC2Transport:
    """Replace only the two exchange ops. Shapes come from torch-npu Meta kernels."""
    def __init__(self, world, rank, force):
        self.world, self.rank, self.force = world, rank, force
        self.pending = {}

    def invoke(self, func, args, kwargs):
        import torch
        from torch.utils._pytree import tree_map
        bound = {a.name: v for a, v in zip(func._schema.arguments, args)}
        bound.update(kwargs)
        if (bound["ep_world_size"], bound["ep_rank_id"]) != (self.world, self.rank):
            raise ValueError("Unexpected MC2 logical group")
        if any(bound.get(k) for k in ("quant_mode", "comm_quant_mode", "shared_expert_rank_num",
                                       "expert_shard_type", "zero_expert_num", "copy_expert_num",
                                       "const_expert_num")) or bound.get("tp_world_size", 0) > 1:
            raise NotImplementedError("Only unquantized, evenly sharded MC2 exchange is supported")
        def meta(t):
            return torch.empty_like(t, device="meta") if isinstance(t, torch.Tensor) else t
        specs = func(*tree_map(meta, args), **tree_map(meta, kwargs))
        ids = bound["expert_ids"]
        if str(func) == DISPATCH:
            out = tuple(torch.zeros_like(t, device=ids.device) for t in specs)
            self.dispatch(bound, out)
            return out
        return self.combine(bound, specs)

    def dispatch(self, bound, out):
        import torch
        x, ids = bound["x"], bound["expert_ids"]
        n, k = ids.shape
        experts = bound["moe_expert_num"]
        local = experts // self.world
        if experts % self.world or len(out[3]) != local:
            raise ValueError("Invalid MC2 expert partition")
        table = ids.cpu().long()
        peers = (_peer_ids(n, k, experts, self.world).clone() if self.force
                 else table.expand(self.world, n, k).clone())
        peers[self.rank] = table
        mask = bound.get("x_active_mask")
        if mask is not None:
            peers[:, ~mask.cpu().bool()] = -1
        start = self.rank * local
        src, rows, choices = torch.where((peers >= start) & (peers < start + local))
        dest = peers[src, rows, choices] - start
        order = dest.argsort(stable=True)
        counts = torch.bincount(dest, minlength=local)
        if len(rows) > len(out[0]):
            raise ValueError("MC2 receive buffer too small")
        out[0][:len(rows)].copy_(x.index_select(0, rows[order].to(x.device)))
        out[3].copy_(counts if bound.get("expert_token_nums_type", 1) else counts.cumsum(0))
        # The opaque combine handle is never sent to HCCL. Retain the local
        # inverse permutation only; remote experts have no outputs on this rank.
        own = src[order] == self.rank
        self.pending[id(out[2])] = (own.nonzero().flatten(), rows[order][own], choices[order][own])

    def combine(self, bound, spec):
        import torch
        x = bound["expand_x"]
        positions, rows, choices = self.pending.pop(id(bound["assist_info_for_combine"]))
        result = torch.zeros_like(spec, device=x.device)
        if len(rows):
            tokens = rows.to(x.device)
            scales = bound["expert_scales"][tokens, choices.to(x.device)]
            values = x.index_select(0, positions.to(x.device)) * scales[:, None].to(x.dtype)
            result.index_add_(0, tokens, values)
        return result
