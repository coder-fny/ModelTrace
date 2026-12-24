"""A5 single-rank baseline. Pass --audit off and the original native capture CLI."""
import json
import shutil
from copy import copy
from time import perf_counter
from unittest.mock import patch

from model_trace import native
from model_trace.engine import runner
from model_trace.acceptance import baseline_transport


def measure(args, cfg, model, cache, delegates, exchanges):
    import torch
    from model_trace.parallel.communication import MC2Transport
    if args.phase != "prefill" or args.audit != "off" or args.parallel.pp != 1:
        raise ValueError("Single-stage --phase prefill --audit off required")
    transport = MC2Transport(args.parallel.ep, args.scenario["ep_rank"], args.enable_force_eplb)
    previous = set()
    rows = []
    for i in range(17):
        mode = "warmup" if i < 2 else "events" if i < 12 else "profile"
        current = copy(args)
        current.output = args.output / f"{mode}{i}"
        current.output.mkdir()
        current.finished_requests = previous
        current.request_prefix = f"step{i}-"
        current.times = {}
        current.last = perf_counter()
        args.scenario["pod"]["calls"] = 0
        if mode == "profile":
            original(current, cfg, model, cache, delegates, exchanges)
            ms = None
        else:
            step = runner.schedule_batch(cfg, cache, current)
            start, end = [torch.npu.Event(enable_timing=True) for _ in range(2)]
            torch.npu.synchronize()
            with baseline_transport(transport, args.parallel.ep):
                start.record()
                model.execute_model(step, intermediate_tensors=None)
                end.record()
            torch.npu.synchronize()
            ms = start.elapsed_time(end)
        batch = model.execute_model_state.input_batch
        lengths = batch.num_scheduled_tokens[:args.tokens].tolist()
        assert lengths == [args.query_len] * args.tokens and batch.seq_lens[:args.tokens].tolist() == [args.query_len] * args.tokens
        assert args.scenario["pod"]["calls"] == 40
        rows.append(dict(mode=mode, step=i, ms=ms, lengths=lengths, pod=dict(args.scenario["pod"])))
        print("MEASURE", rows[-1], flush=True)
        (args.output / "steps.json").write_text(json.dumps(rows, indent=2))
        model.execute_model_state = None
        previous = {current.request_prefix + str(j) for j in range(args.tokens)}
    shutil.copyfile(current.output / "trace.json", args.output / "trace.json")


if __name__ == "__main__":
    original = runner.capture
    with patch.object(runner, "capture", measure):
        native.main()
