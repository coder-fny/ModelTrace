"""Logical ranks and native parallel constraints. Importable without torch or vLLM."""
from dataclasses import dataclass, asdict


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

    def scenario(self, n, context):
        if n <= 0 or context < 0:
            raise ValueError("Invalid input dimensions")
        if n % self.sp:
            raise ValueError("MoE SP requires a local batch divisible by sp")
        if self.ep > 1 and self.tp * self.dp != self.ep:
            raise ValueError("Native EP size must equal TP times DP")
        return dict(**asdict(self), tokens=n, global_batch=n*self.dp, context=context,
                    shard_tokens=n // self.sp, ep_rank=(self.rank * self.tp + self.tp_rank) % self.ep)
