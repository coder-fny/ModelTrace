"""Validate a complete group of single-rank MLA decode captures."""
import json
import sys
from pathlib import Path

from examples.check_runner import check


def check_group(directories):
    runs = []
    for directory in directories:
        check(directory)
        graph = json.loads((directory / "execution_graph.json").read_text())
        run, = graph["runs"]
        assert "route" not in run and run["dcp"]["world_size"] == len(directories)
        assert run["dcp"]["rank"] == run["cp_rank"] == run["tp_rank"] % run["cp"]
        runs.append((graph["model_config"], run, json.loads((directory / "kv_metadata.json").read_text())))
    assert {r["cp_rank"] for _, r, _ in runs} == set(range(len(directories)))
    config, first, planes = runs[0]
    for model, run, resources in runs:
        assert model == config and resources.keys() == planes.keys()
        for key in ("context", "tokens", "tp", "cp", "layer_range", "rank", "pp_rank"):
            assert run[key] == first[key]
        assert run["tp_rank"] // run["cp"] == first["tp_rank"] // first["cp"]
    for name in planes:
        shards = [resources[name] for _, _, resources in runs]
        for i in range(first["tokens"]):
            assert sum(s["local_history_lens"][i] for s in shards) == first["context"]
            assert sum(s["local_kv_lens"][i] for s in shards) == first["context"] + 1
            assert sum(s["slot_mapping"][i] >= 0 for s in shards) == 1
    print("Verified DCP KV partition and unique slot ownership across", len(directories), "ranks")


if __name__ == "__main__":
    check_group([Path(p) for p in sys.argv[1:]])
