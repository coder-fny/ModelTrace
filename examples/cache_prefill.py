"""Plan and consolidate POD replay for the single-A5 DSV4.1 prefill fixture."""
import argparse
from collections import Counter, defaultdict
import json
import os
import subprocess
import sys
from pathlib import Path
from statistics import median
from types import SimpleNamespace

from op_model import npu_cache as cache
from op_model.device_bench import select, cached_bench
from op_model.store import _connect


def run(folder, mode):
    root = folder/'trace'
    target = cache.read(cache.target_file(root))
    db = cache.database()
    cases,_ = select(root)
    measured = cache.lookup(db,target,cases,11,cache.PROFILE_METHODS)
    hits = cache.matching_kernels(root,cases,measured)
    owners = {r["node"]:k for k,c in cases.items() for r in c["refs"]}
    nodes = cache.read(root/"device_graph.json")["nodes"]
    counts = Counter(n['operator_id'] for n in nodes)
    if None in counts or set(counts)-owners.keys():
        raise ValueError("unlinked kernels")
    keys = set(cases)-hits.keys()
    stats = dict(cases=len(cases),hits=len(hits),missing=len(keys),calls=len(counts),
                 cached_calls=sum(owners[n] in hits for n in counts),
                 kernels=len(nodes),cached_kernels=sum(owners[n["operator_id"]] in hits for n in nodes))
    print(mode,stats,flush=True)
    if mode=="plan":
        # Reuse only previously exercised isolated entries; defer context-sensitive ops.
        with _connect(db) as con:
            isolated = {r[0] for r in con.execute("""SELECT DISTINCT op FROM cases JOIN measurements
                       USING(case_id) WHERE env_id=? AND json_extract(measurements.payload,'$.implementation')='isolated'""",
                       (cache.environment(target),))}
        isolated.discard("aten.index_select.default")
        plan = dict(stats,hit_ids=sorted(hits),missing_ids=sorted(keys),isolated_ops=sorted(isolated))
        with (folder/"initial.json").open("x") as f:
            json.dump(plan,f,indent=2)
    if mode=="isolated":
        ops = cache.read(folder/"initial.json")["isolated_ops"]
        if any(cases[k]["spec"]["op"] in ops for k in keys):
            cached_bench(SimpleNamespace(folder=root,output=folder/"isolated",projection=False,repeat=11),
                         db,target,ops=ops)
        return run(folder,"pending")
    if mode=="pending":
        (folder/"wanted.json").write_text(json.dumps(sorted(keys)))
        print(Counter(cases[k]["spec"]["op"] for k in keys))
    if mode=="estimate":
        if keys:
            raise ValueError("missing cases")
        initial = cache.read(folder/"initial.json")
        by_step = defaultdict(float)
        offsets = Counter()
        detail = []
        for n in nodes:
            op = n["operator_id"]
            key = owners[op]
            m = hits[key]
            i = offsets[op]
            offsets[op]+=1
            kernel=m["kernels"][i]
            assert n["width"]==1 and n["name"]==kernel["name"]
            us = median(kernel["samples_us"])
            by_step[n["step"]] = max(by_step[n["step"]],us)
            detail.append(dict(node=op,case_id=key,measurement_id=m["measurement_id"],
                          kernel=kernel["name"],us=us,cached=key in initial["hit_ids"],source=m["implementation"]))
        stats.update(sum_ms=sum(r["us"] for r in detail)/1000,busy_ms=sum(by_step.values())/1000,
                     cached_ms=sum(r["us"] for r in detail if r["cached"])/1000)
        print(stats)
        (folder/"estimate.json").write_text(json.dumps(dict(summary=stats,details=detail),indent=2))


def replay_missing(folder, serve):
    """Use a separate worker process only when live model state is still necessary."""
    if not (folder/"initial.json").exists():
        run(folder,"plan")
    subprocess.run([sys.executable,"-m","examples.cache_prefill",str(folder),"isolated"],check=True)
    wanted = folder/"wanted.json"
    if cache.read(wanted):
        root = folder/"trace"
        info = cache.read(root/"acceptance.json")
        if info["batch"]!=1 or info["phase"]!="prefill" or info["load_format"]!="dummy":
            raise ValueError("expected a single dummy prefill")
        env = dict(os.environ,MT_CASES=str(root),MT_EXTRA=str(wanted),MT_COMBINED="1")
        subprocess.run([sys.executable,"-m","examples.measure_bound","--serve-file",str(serve),
                        "--phase","prefill","--rank","0","--batch-size","1","--prompt-len",
                        str(info["scheduled_tokens"]),"--series","--artifacts",str(folder/"bound")],
                       env=env,check=True)
    if not (folder/"estimate.json").exists():
        run(folder,"estimate")
    else:
        run(folder,"pending")
        if cache.read(wanted):
            raise ValueError("some device cases still need measurement")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("mode",choices=["plan","isolated","pending","estimate","replay"])
    p.add_argument("--serve-file",type=Path,default=Path("single.serve"))
    a=p.parse_args()
    if a.mode=="replay":
        replay_missing(a.folder.resolve(),a.serve_file)
    else:
        run(a.folder,a.mode)
