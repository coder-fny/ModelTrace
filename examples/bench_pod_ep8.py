"""Run with torchrun --standalone --nproc-per-node=1 (or 8) on A5."""
import json
import os
from pathlib import Path
from statistics import median

import torch
import torch.distributed as dist
import torch_npu
import deep_gemm_pod as pod


def main():
    rank = int(os.environ['LOCAL_RANK'])
    torch.npu.set_device(rank)
    dev = f'npu:{rank}'
    dist.init_process_group('hccl')
    group = dist.group.WORLD
    world = group.size()
    assert world in (1, 8) and group.rank() == rank
    probe = torch.ones(1, device=dev)
    dist.all_reduce(probe)
    assert probe.item() == world
    pod.set_num_sms(32)
    h, i, cap, topk = 5120, 2304, 16384, 6
    buf = pod.SymmBuffer(group, 48*world, cap, topk, h, i,
                         num_shared_experts=1, input_dtype=torch.int8)
    assert buf.mma_type == 'fp4xfp4'
    torch.manual_seed(42 + rank)

    def pair(n, k, shared=False):
        dims = () if shared else (48,)
        if shared:
            w = torch.randint(0, 64, (n, k), device=dev, dtype=torch.uint8).view(torch.float8_e4m3fn)
        else:
            w = torch.randint(-128, 128, (*dims, n, k//2), device=dev, dtype=torch.int8)
        sf = torch.full((*dims, n, k//64), 0x7878, device=dev, dtype=torch.int16)
        return w, sf

    w1, w2 = buf.transform_weights(pair(i*2,h), pair(h,i))
    s1, s2 = buf.transform_weights(pair(i*2,h,True), pair(h,i,True))
    results = []
    for n in (cap, 128):
        from vllm_ascend.ops.fused_moe.force_eplb import _build_round_robin_topk
        ids = _build_round_robin_topk(num_tokens=n, top_k=6, num_logical_experts=48*world,
                                     ep_size=world, ep_rank=rank, device=torch.device(dev),
                                     dtype=buf.topk_idx.dtype)
        target = ids.cpu().long() // 48
        buf.topk_idx[:n].copy_(ids)
        buf.topk_weights[:n].fill_(1/6)
        q = buf.mhc_outputs(n, use_a4=True)
        q['y_fp8'].view(torch.uint8).random_(0,64)
        q['y_fp4'].view(torch.uint8).random_(0,256)
        for key in ('y_fp8_routed_sf', 'y_routed_sf'):
            q[key].view(torch.uint8).fill_(124)
        y = torch.empty((n,h),device=dev,dtype=torch.bfloat16)

        def launch(stats=None):
            pod.fp8_fp4_mega_moe(y,w1,w2,buf,shared_l1_weights=s1,shared_l2_weights=s2,
                                 activation_clamp=10.,low_latency=False,y_fp4=q['y_fp4'],
                                 cumulative_local_expert_recv_stats=stats)

        counts = torch.zeros(48,dtype=torch.int32,device=dev)
        launch(counts)
        torch.npu.synchronize()
        print('checked',rank,n,counts.sum().item(),counts.min().item(),counts.max().item(),flush=True)
        assert counts.tolist()==[n//8]*48
        for _ in range(5):
            launch()
        torch.npu.synchronize()
        a,b = (torch.npu.Event(enable_timing=True) for _ in range(2))
        times = []
        for _ in range(31):
            dist.barrier()
            torch.npu.synchronize()
            a.record()
            launch()
            b.record()
            b.synchronize()
            times.append(a.elapsed_time(b))
        record = dict(rank=rank, ms=times, received=counts.tolist(),
                      remote=int((target!=rank).sum()), finite=bool(torch.isfinite(y.float()).all()),
                      max_abs=y.float().abs().max().item())
        gathered = [None]*world
        dist.all_gather_object(gathered,record)
        assert all(g['finite'] and g['max_abs']>0 for g in gathered)
        if rank==0:
            slow = list(map(max,zip(*(g['ms'] for g in gathered))))
            row = dict(tokens=n, world=world, p50_ms=median(slow), p95_ms=sorted(slow)[29],
                       rank_p50_ms=[median(g['ms']) for g in gathered], samples=gathered)
            print('RESULT',n,row['p50_ms'],row['rank_p50_ms'],flush=True)
            results.append(row)
            Path(f'epbench/ep{world}.json').write_text(json.dumps(results,indent=2))
    dist.barrier()
    buf.destroy()
    dist.destroy_process_group()


if __name__=='__main__':
    main()
