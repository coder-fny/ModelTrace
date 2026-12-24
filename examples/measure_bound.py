"""Supplement OP-Model cases requiring live A5 worker buffers. Use only with the dummy EP8 fixture."""
from collections import defaultdict, deque
from pathlib import Path
import json
import os
from unittest.mock import patch
from model_trace import native
from model_trace.engine import runner


def measure(args, cfg, model, kv_cache, exchanges):
    import torch
    from model_trace import trace_view
    from model_trace.recording import native_call
    from model_trace.recording.dispatch import DispatchRecorder
    from op_model.device_bench import select
    from op_model import npu_cache as cache
    from op_model.replay import verify_launches
    from model_trace.acceptance import baseline_transport
    from model_trace.parallel.communication import MC2Transport
    root = Path(os.environ["MT_CASES"])
    assert args.phase == "prefill" and args.tokens == 1 and args.scheduled == args.query_len and cfg.load_config.load_format == "dummy"
    cases,status=select(root)
    target_path = cache.target_file(root)
    cached = {}
    if target_path.is_file():
        target = cache.read(target_path)
        db = cache.database()
        cached = cache.matching_kernels(root, cases, cache.lookup(db,target,cases,11,cache.PROFILE_METHODS))
        print("Skipping",len(cached),"cached device cases")
        if len(cached)==len(cases):
            (args.output/"measurements.json").write_text("[]")
            return
    keys={ref['node']:key for key,c in cases.items() for ref in c["refs"]}
    pending=defaultdict(deque)
    graph=json.loads((root/"execution_graph.json").read_text())
    for n in graph["runs"][0]["nodes"]:
        if n["id"] in keys and n["kind"]=="call_function":
            pending[n["op"]].append(keys[n["id"]])
    results={}
    from triton.runtime.jit import JITFunction
    combined = os.getenv("MT_COMBINED") == "1"
    extra=os.getenv("MT_EXTRA")
    wanted=set(json.loads(Path(extra).read_text())) if extra else set()
    original_launch=JITFunction.run
    def launch(kernel,*pos,**kw):
        op=f"triton.{kernel.fn.__module__}.{kernel.fn.__name__}"
        if extra and not kw.get("warmup") and pending.get(op):
            bench(op, original_launch,(kernel,*pos),kw)
        return original_launch(kernel,*pos,**kw)
    # Only repeat known pure kernels and kernels that overwrite their own outputs.
    targets={"vllm_ascend.dsv41_mega_mhc_moe.default","vllm_ascend.dsv41_deepgemm_mhc.default",
             "vllm_ascend.mixed_quant_sparse_flash_mla_metadata.default",
             "vllm_ascend.quant_lightning_indexer_metadata.default",
             "vllm_ascend.quant_sparse_lightning_indexer_metadata.default"}
    def bench(op,func,pos,kw):
        key=pending[op].popleft()
        if key in cached or key in results or (extra and key not in wanted):
            return
        if op.endswith('mega_mhc_moe.default'):
            assert cases[key]["spec"]["args"][-2]==pos[-2]
        for _ in range(2):
            func(*pos,**kw)
        torch.npu.synchronize()
        with torch.profiler.record_function("ReplayOp/"+key):
            for _ in range(11):
                func(*pos,**kw)
                torch.npu.synchronize()
        results[key]=dict(case_id=key,op=op,status="passed",repeat=11)
        print("Timed",op,key[:8],flush=True)
    orig=DispatchRecorder.invoke
    begin=native_call.begin
    def invoke(self,fn,pos,kw):
        if extra and str(fn) not in targets:
            key=keys.get("op"+str(len(self.records)))
            if key in wanted and key not in results:
                assert cases[key]["spec"]["op"]==str(fn)
                pending[str(fn)]=deque([key])
                bench(str(fn),fn,pos,kw)
        elif (combined or not extra) and str(fn) in targets:
            bench(str(fn),fn,pos,kw)
        return orig(self,fn,pos,kw)
    def entry(rec,frame,path,index,folder):
        if path.split(".")[-1] in {"mixed_quant_sparse_flash_mla","quant_lightning_indexer","quant_sparse_lightning_indexer"}:
            fn=frame.f_globals[frame.f_code.co_name]
            pos,kw,_=native_call.arguments(frame,fn)
            bench("native."+path,fn,pos,kw)
        return begin(rec,frame,path,index,folder)
    transport=MC2Transport(args.parallel.ep,args.scenario['ep_rank'],args.enable_force_eplb)
    prev=set()
    with baseline_transport(transport,args.parallel.ep):
        for i in range(2):
            args.finished_requests=prev
            args.request_prefix=f"warm{i}-"
            step=runner.schedule_batch(cfg,kv_cache,args)
            model.execute_model(step,intermediate_tensors=None)
            torch.npu.synchronize()
            model.execute_model_state=None
            prev=set(step.num_scheduled_tokens)
    args.finished_requests=prev
    args.request_prefix="measure-"
    args.native_plan=root/"session/discovery/native_plan.json"
    args.scenario["pod"]["calls"]=0
    with (patch.object(DispatchRecorder,"invoke",invoke),patch.object(native_call,"begin",entry),
          patch.object(JITFunction,"run",launch),patch.object(trace_view,"build",lambda d:None)):
        runner.capture(args,cfg,model,kv_cache,args.delegates,exchanges)
    rows=list(results.values())
    trace=json.loads((args.output/"trace.json").read_text())
    verify_launches(trace if isinstance(trace,list) else trace["traceEvents"],rows)
    (args.output/"measurements.json").write_text(json.dumps(rows))
    if target_path.is_file() and rows:
        selected = {k:cases[k] for k in results}
        records = {}
        for method in ("runner_extra","runner_bound"):
            group = {k:c for k,c in selected.items() if
                     (c["spec"]["op"] in targets or c["spec"]["op"].startswith("native.")) ==
                     (method=="runner_bound")}
            if group:
                records.update(cache.profile_records(args.output,group,method))
        matched = cache.matching_kernels(root,selected,records)
        cache.store(db,target,selected,matched,args.output/"measurements.json")
        if len(matched)!=len(rows):
            raise ValueError("Some worker measurements did not match their device kernels")
    print("Bound cases",len(rows))


if __name__=="__main__":
    with patch.object(runner,"capture_series",measure):
        native.main()
