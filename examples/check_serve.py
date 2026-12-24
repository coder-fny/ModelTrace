"""Exercise the actual vLLM CLI parser in a fresh worker image without serving."""
from argparse import Namespace
from pathlib import Path

from model_trace.engine.serve import logical_config, parse_engine


def main():
    ranks = Namespace(rank=3, tp_rank=None, pp_rank=None)
    flash = parse_engine(Path("examples/dsv41-ep64.serve").read_text())
    logical = logical_config(flash, ranks)
    assert (flash.model, flash.dtype, flash.block_size) == ("examples/demo-dsv41", "bfloat16", 128)
    assert flash.hf_overrides == {"quantization_config": None}
    assert logical["ep"] == logical["dp"] == 64 and logical["enable_force_eplb"]
    assert logical["rank"] == 3
    other = parse_engine("vllm serve examples/demo-dsv2-lite -tp 2 -dp 4 --decode-context-parallel-size 2 "
                         "--max-model-len 4096 --port 8100 --served-model-name alias")
    logical = logical_config(other, ranks)
    assert other.model == "examples/demo-dsv2-lite" and other.max_model_len == 4096
    assert (logical["tp"], logical["dp"], logical["ep"], logical["cp"]) == (2, 4, 1, 2)
    print("Native serve parser checks passed")


if __name__ == "__main__":
    main()
