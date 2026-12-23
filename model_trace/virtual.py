"""Shape-only collectives for symmetric replicas on one device."""
from dataclasses import dataclass
import weakref
from contextlib import contextmanager, ExitStack


@dataclass(frozen=True)
class VirtualGroup:
    world_size: int
    rank_in_group: int

    def __post_init__(self):
        if not 0 <= self.rank_in_group < self.world_size:
            raise ValueError("Rank outside virtual group")

    @property
    def unique_name(self):
        return f"model_trace_tp_{self.world_size}_{self.rank_in_group}"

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
        return x.chunk(self.world_size, dim)[self.rank_in_group] * self.world_size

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
            raise ValueError(f"Unexpected dispatch size: {ids.shape=}, {counts=}")
        return ids.new_tensor(rows).view_as(ids) + self.rank_in_group * len(counts)


    # vLLM's torch.library collective implementations call these entry points.
    _all_reduce_out_place = all_reduce
    _all_gather_out_place = all_gather
    _reduce_scatter_out_place = reduce_scatter


@contextmanager
def tensor_parallel(cfg, parallel):
    """After physical worker init, expose a logical TP group to native layers."""
    from unittest.mock import patch
    from vllm.distributed import parallel_state as ps

    if parallel.tp == 1:
        yield
        return
    import torch

    class RegisteredGroup(VirtualGroup):
        device_communicator = None  # Route in-place collectives through the coordinator.
        # Keep simulated collectives visible as calls in the execution graph.
        def all_reduce(self, x):
            return torch.ops.vllm.all_reduce(x, self.unique_name)

        def all_gather(self, x, dim=-1):
            return torch.ops.vllm.all_gather(x, dim, self.world_size, self.unique_name)

        def reduce_scatter(self, x, dim=-1):
            return torch.ops.vllm.reduce_scatter(x, dim, self.world_size, self.unique_name)

    group = RegisteredGroup(parallel.tp, parallel.tp_rank)
    with ExitStack() as stack:
        stack.enter_context(patch.object(cfg.parallel_config, "tensor_parallel_size", parallel.tp))
        for name in ("_TP", "_ETP"):
            stack.enter_context(patch.object(ps, name, group))
        if group.unique_name in ps._groups:
            raise RuntimeError("Virtual TP group already registered")
        ps._groups[group.unique_name] = weakref.ref(group)
        stack.callback(ps._groups.pop, group.unique_name, None)
        yield


class PipelineGroup(VirtualGroup):
    @property
    def is_first_rank(self):
        return self.rank_in_group == 0

    @property
    def is_last_rank(self):
        return self.rank_in_group == self.world_size - 1


class SingleStepRelay:
    """No previous sample or speculative auxiliary outputs in a single decode."""

    def configure_aux_hidden_state_relay(self, model):
        pass

    def get_prev_sampled_outputs(self):
        return None

    def relay_aux_hidden_states(self, incoming, outgoing):
        return outgoing


@contextmanager
def partition_worker(cfg, runner, parallel):
    from unittest.mock import patch
    from vllm.distributed import parallel_state as ps

    with ExitStack() as stack:
        if parallel.sp > 1:
            # Balanced virtual EP already supplies the received shard at dispatch.
            # A second EP gather would duplicate the rows before expert routing.
            from vllm_ascend.ops.fused_moe.prepare_finalize import PrepareAndFinalizeWithAllGather
            stack.enter_context(patch.object(PrepareAndFinalizeWithAllGather,
                                             "_use_ep_sequence_parallel", lambda self: False))
            stack.enter_context(patch.object(type(cfg.parallel_config), "use_sequence_parallel_moe",
                                             property(lambda self: True)))
        if parallel.pp > 1:
            group = PipelineGroup(parallel.pp, parallel.pp_rank)
            stack.enter_context(patch.object(ps, "_PP", group))
            stack.enter_context(patch.object(cfg.parallel_config, "pipeline_parallel_size", parallel.pp))
            for field, value in (("use_pp", True), ("is_first_pp_rank", group.is_first_rank),
                                 ("is_last_pp_rank", group.is_last_rank), ("pp_handler", SingleStepRelay())):
                stack.enter_context(patch.object(runner, field, value))
        yield
