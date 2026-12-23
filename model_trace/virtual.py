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

    def exchange_into(self, output, value):
        """Each symmetric sender contributes its slice for this destination."""
        if value.size(0) % self.world_size or output.shape != value.shape:
            raise ValueError("Unequal DCP chunks")
        part = value.chunk(self.world_size, dim=0)[self.rank_in_group]
        output.view(self.world_size, *part.shape).copy_(part.unsqueeze(0))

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


    @property
    def last_rank(self):
        return self.world_size - 1

    group_ranks = [[0]]  # The sample broadcast subgroup has one physical participant.

    def make_sibling_device_group(self, **kwargs):
        from vllm.distributed import parallel_state as ps
        return ps.get_world_group().make_sibling_device_group(**kwargs)


class DataGroup(VirtualGroup):
    dead_dp_ranks = ()

    def cpu_all_reduce_(self, tensor):
        if tensor.shape[-1] != self.world_size:
            raise NotImplementedError("Expected rank-indexed DP scheduling data")
        tensor.copy_(tensor[..., self.rank_in_group, None].clone())


@contextmanager
def expert_groups(cfg, parallel):
    """Virtual transport for native MoE gather/scatter, preserving gate decisions."""
    if parallel.dp == parallel.ep == 1:
        if parallel.sp > 1:
            raise ValueError("Native MoE SP requires expert parallelism")
        yield
        return
    from unittest.mock import patch
    from vllm.distributed import parallel_state as ps
    from types import SimpleNamespace
    from vllm_ascend import ascend_forward_context as asc
    from vllm_ascend.distributed import parallel_state as aps

    class ExpertGroup(VirtualGroup):
        # Unused hardware collectives need a registration handle at construction.
        device_communicator = SimpleNamespace(all2all_manager=SimpleNamespace(support_fault_tolerance=False))
        device_group = ps.get_world_group().device_group

    pc = cfg.parallel_config
    with ExitStack() as stack:
        stack.enter_context(patch.object(pc, "data_parallel_size", parallel.dp))
        stack.enter_context(patch.object(pc, "data_parallel_rank", parallel.rank))
        stack.enter_context(patch.object(ps, "_DP", DataGroup(parallel.dp, parallel.rank)))
        if parallel.ep > 1:
            group = ExpertGroup(parallel.ep, parallel.rank * parallel.tp + parallel.tp_rank)
            stack.enter_context(patch.object(ps, "_EP", group))
            stack.enter_context(patch.object(aps, "_MC2", group))
            # A single device cannot launch a multi-rank fused HCCL transport.
            stack.enter_context(patch.object(asc, "select_moe_comm_method",
                                             lambda *a, **kw: asc.MoECommType.ALLGATHER))
        if bool(pc.use_sequence_parallel_moe) != (parallel.sp > 1):
            raise RuntimeError("Requested SP does not match native parallel configuration")
        yield


@contextmanager
def initialize_worker(worker, cfg, parallel):
    """Keep HCCL single-rank while constructing the native runner with logical groups."""
    from unittest.mock import patch
    exchanges = []

    import torch.distributed as dist
    from vllm.distributed import parallel_state as ps
    pc = cfg.parallel_config
    physical_init = worker._init_worker_distributed_environment
    original_exchange = dist.all_to_all_single

    class DecodeGroup(VirtualGroup):
        unique_name = "model_trace_dcp"
        ranks = list(range(parallel.tp_rank - parallel.cp_rank,
                           parallel.tp_rank - parallel.cp_rank + parallel.cp))

        def all_gather(self, x, dim=-1):
            import torch
            return torch.ops.vllm.all_gather(x, dim, self.world_size, self.unique_name)

    dcp = DecodeGroup(parallel.cp, parallel.cp_rank)

    def exchange(output, input, output_split_sizes=None, input_split_sizes=None, group=None, async_op=False):
        if group is not dcp:
            return original_exchange(output, input, output_split_sizes, input_split_sizes, group, async_op)
        if async_op or output_split_sizes or input_split_sizes or input.shape != output.shape:
            raise NotImplementedError("DCP requires synchronous equal-sized all-to-all")
        import torch
        with torch.profiler.record_function("MTCommunication/Simulated DCP AllToAll"):
            dcp.exchange_into(output, input)
        exchanges.append(list(input.shape))

    with ExitStack() as stack:
        def init():
            with (patch.object(pc, "world_size", 1), patch.object(pc, "tensor_parallel_size", 1),
                  patch.object(pc, "decode_context_parallel_size", 1),
                  patch.object(pc, "pipeline_parallel_size", 1),
                  patch.object(pc, "enable_expert_parallel", False)):
                physical_init()
            stack.enter_context(tensor_parallel(cfg, parallel))
            if parallel.pp > 1:
                stack.enter_context(patch.object(ps, "_PP", PipelineGroup(parallel.pp, parallel.pp_rank)))
            stack.enter_context(expert_groups(cfg, parallel))
            if parallel.cp == 1:
                return
            stack.enter_context(patch.object(ps, "_DCP", dcp))
            if dcp.unique_name in ps._groups:
                raise RuntimeError("Virtual DCP group already registered")
            ps._groups[dcp.unique_name] = weakref.ref(dcp)
            stack.callback(ps._groups.pop, dcp.unique_name)
            stack.enter_context(patch.object(dist, "all_to_all_single", exchange))

        with patch.object(worker, "_init_worker_distributed_environment", init):
            worker.init_device()
        yield exchanges
