"""Shape-only collectives for symmetric replicas on one device."""
from dataclasses import dataclass


@dataclass(frozen=True)
class VirtualGroup:
    world_size: int
    rank_in_group: int

    def __post_init__(self):
        if not 0 <= self.rank_in_group < self.world_size:
            raise ValueError("Rank outside virtual group")

    def size(self):
        return self.world_size

    @property
    def device_group(self):
        return self

    def all_reduce(self, x):
        return x * self.world_size

    def all_gather(self, x, dim=-1):
        import torch
        return torch.cat([x] * self.world_size, dim=dim)

    def reduce_scatter(self, x, dim=-1):
        if x.size(dim) % self.world_size:
            raise ValueError("Unequal scatter chunks")
        return self.all_reduce(x.chunk(self.world_size, dim)[self.rank_in_group])

    def all_to_all(self, x, send, receive):
        import torch
        if (len(send) != self.world_size or len(receive) != self.world_size
                or min(*send, *receive) < 0 or sum(send) != len(x)):
            raise ValueError("Invalid virtual splits")
        if not len(x) and sum(receive):
            raise ValueError("No local replica to represent remote rows")
        if not sum(receive):
            return x[:0]
        return x.index_select(0, torch.arange(sum(receive), device=x.device) % len(x))

    def local_ids(self, ids, counts):
        """Map balanced incoming token copies to this rank's global expert IDs."""
        rows = [i for r in range(max(counts, default=0))
                for i, count in enumerate(counts) if r < count]
        if len(rows) != ids.numel():
            raise ValueError("Uneven rank load requires variable-size dispatch")
        return ids.new_tensor(rows).view_as(ids) + self.rank_in_group * len(counts)
