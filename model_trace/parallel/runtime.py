"""Logical rank and paged decode layout. Importable without torch or vLLM."""
from dataclasses import dataclass, asdict
from model_trace.parallel.routing import routing


@dataclass(frozen=True)
class Parallel:
    tp: int = 1
    dp: int = 1
    ep: int = 1
    rank: int = 0
    tp_rank: int = 0
    pp: int = 1
    pp_rank: int = 0
    cp: int = 1
    cp_rank: int = 0
    sp: int = 1

    def __post_init__(self):
        if any(type(v) is not int for v in asdict(self).values()):
            raise ValueError("Expected integer parallel sizes")
        if not 0 <= self.tp_rank < self.tp:
            raise ValueError("TP must be positive and tp_rank in [0, TP)")
        if not 0 <= self.pp_rank < self.pp or not 0 <= self.cp_rank < self.cp:
            raise ValueError("Invalid PP or CP size/rank")
        if self.tp % self.cp or self.cp_rank != self.tp_rank % self.cp:
            raise ValueError("DCP reuses TP ranks: cp must divide tp and cp_rank must equal tp_rank % cp")
        if self.sp not in (1, self.tp) or (self.sp > 1 and self.pp > 1):
            raise ValueError("Native MoE SP requires sp=tp and pp=1")
        if self.ep < 1 or self.dp < 1 or (self.dp * self.tp) % self.ep or not 0 <= self.rank < self.dp:
            raise ValueError("EP must divide DP times TP and rank must be in [0, DP)")

    def scenario(self, n, context, experts=0, topk=0, *, native=False):
        if n <= 0 or context < 0:
            raise ValueError("Invalid decode dimensions")
        # Native callers validate MoE support after vLLM resolves the model.
        if not native and not experts and self.ep != 1:
            raise ValueError("EP requires an expert adapter")
        if self.sp > 1 and ((not native and not experts) or n % self.sp):
            raise ValueError("MoE SP requires a local batch divisible by sp")
        result = dict(**asdict(self), tokens=n, global_batch=n*self.dp, context=context,
                      shard_tokens=n // self.sp)
        if native:
            if self.ep > 1 and self.tp * self.dp != self.ep:
                raise ValueError("Native EP size must equal TP times DP")
            return dict(result, ep_rank=(self.rank * self.tp + self.tp_rank) % self.ep)
        route = routing(experts, topk, self.ep, n // self.sp, self.rank % self.ep) if experts else {}
        return dict(result, ep_rank=self.rank % self.ep, route=route)


@dataclass(frozen=True)
class Pages:
    batch: int
    length: int
    block: int = 128

    def __post_init__(self):
        if min(self.batch, self.length, self.block) < 1:
            raise ValueError("Empty KV plane")

    @property
    def pages(self):
        return (self.length+self.block-1)//self.block

    def mapping(self, device):
        import torch
        table = torch.arange(self.batch*self.pages, dtype=torch.int32, device=device).view(self.batch, -1)
        offsets = torch.full_like(table[:, -1], (self.length-1) % self.block)
        return table, torch.stack((table[:, -1], offsets), -1)

    def allocate(self, heads, width, *, device, dtype, planes=1):
        import torch
        shape = (self.batch*self.pages, self.block, heads, width)
        return torch.zeros(((planes,) if planes > 1 else ()) + shape, device=device, dtype=dtype)

    def active(self, cache):
        return cache.view(self.batch, self.pages*self.block, -1)[:, self.length-1]
