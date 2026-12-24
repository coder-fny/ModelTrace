"""Real A2 rank-local operator checks. Routing is synthetic; no communication."""
import json
from pathlib import Path
import torch
import torch_npu

from model_trace.parallel.routing import routing

H, M = 5120, 2304


def gmm(x, w, counts):
    return torch_npu.npu_grouped_matmul(
        [x], [w.transpose(1, 2)], group_list=counts, split_item=3,
        group_type=0, group_list_type=1)[0]


def check(batch, ep, rank):
    expert_counts = routing(384, 6, ep, batch, rank)["expert_tokens"]
    e, rows = len(expert_counts), sum(expert_counts)
    # Map each global top-k slot to its source token, grouped by local expert.
    tokens = [slot // 6 for expert in range(rank, 384, ep)
              for slot in range(expert, batch * ep * 6, 384)]
    assert len(tokens) == rows
    def rand(*dims):
        return torch.randn(*dims, device="npu", dtype=torch.bfloat16) * 0.01
    x = rand(batch * ep, H).index_select(0, torch.tensor(tokens, device="npu"))
    counts = torch.tensor(expert_counts, device="npu", dtype=torch.int64)
    up = rand(e, 2*M, H)
    down = rand(e, H, M)
    a = gmm(x, up, counts)
    y = torch_npu.npu_swiglu(a, dim=-1)
    z = gmm(y, down, counts)
    assert [list(t.shape) for t in (a,y,z)] == [[rows, 2*M], [rows,M], [rows,H]]
    # Independent per-expert linear and activation reference on the same device.
    refs = []
    for i, part in enumerate(x.split(expert_counts)):
        if len(part):
            gate, value = torch.nn.functional.linear(part, up[i]).chunk(2, -1)
            refs.append(torch.nn.functional.linear(torch.nn.functional.silu(gate)*value, down[i]))
    ref = torch.cat(refs)
    torch.npu.synchronize()
    torch.testing.assert_close(z, ref, rtol=0.03, atol=0.003)
    return dict(batch=batch, ep=ep, rank=rank, counts=expert_counts,
                shapes=[list(t.shape) for t in (x,up,a,y,down,z)],
                max_abs_error=(ref-z).abs().max().item(), passed=True)


def check_dense(batch):
    """Check full-width projection dimensions without allocating a full model."""
    from model_trace.dsv41_ep import simulate
    result = {}
    for op in simulate(batch, 64)["ops"]:
        name = op["name"]
        if name not in {"Q A", "Q B", "O A", "O B", "Gate", "Shared Up", "Shared Down"}:
            continue
        x, w = [torch.randn(*shape, device="npu", dtype=torch.bfloat16) for shape in op["inputs"]]
        out = torch.nn.functional.linear(x, w)
        assert list(out.shape) == op["outputs"][0]
        assert torch.isfinite(out).all().item()
        result[name] = list(out.shape)
        if name == "Gate":
            result["TopK"] = list(out.topk(6).indices.shape)
            assert result["TopK"] == [batch, 6]
    return result


if __name__ == "__main__":
    torch.npu.set_device(0)
    torch.manual_seed(42)
    dense = {b: check_dense(b) for b in (1, 4, 64)}
    results = []
    for ep,b,rank in [(64,4,0),(64,1,0),(64,64,0),(64,17,63),
                      (32,4,0),(16,4,0),(8,4,0)]:
        with torch.no_grad():
            results.append(check(b,ep,rank))
        print(results[-1], flush=True)
        Path("gmm_checks.json").write_text(json.dumps(dict(
            device=torch.npu.get_device_name(0), torch=str(torch.__version__),
            torch_npu=str(torch_npu.__version__), dtype="bfloat16",
            dense=dense, results=results), indent=2))
