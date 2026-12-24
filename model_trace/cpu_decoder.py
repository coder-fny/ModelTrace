"""DSV4.1 decoder-only CPU probe. No device, recorded traces or weights required."""
import argparse
from contextlib import nullcontext
import ast
import json
from pathlib import Path
import shlex
from types import SimpleNamespace as NS

import torch
from torch import nn

from model_trace.cpu.ascend_meta import load
from model_trace.recording.dispatch import DispatchRecorder
from model_trace.operators import cpu_trace


class Norm(nn.Module):
    def __init__(self, width, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(width, dtype=torch.bfloat16))
        self.eps = eps

    def forward(self, x):
        return torch.ops.npu.npu_rms_norm(x, self.weight, self.eps)[0]


def decoder(ascend, options):
    """Isolate upstream forward methods from import-time hardware initialization."""
    package = ascend / "vllm_ascend"
    source = package/"models/deepseek_v41/model.py"
    tree = ast.parse(source.read_text())
    classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
    options.ascend_compilation_config = NS(enable_super_kernel=False)
    env = dict(torch=torch, nn=nn, RMSNorm=Norm, mega_mhc=torch.ops.vllm_ascend.dsv41_deepgemm_mhc.default,
               mega_mhc_moe=torch.ops.vllm_ascend.dsv41_mega_mhc_moe.default,
               get_ascend_config=lambda: options,
               HardwareCapability=NS(DEEPGEMM_MEGA_MHC=True),
               get_current_hardware_profile=lambda: NS(supports=lambda capability: capability),
               _engram_enabled_for_runtime=lambda *a: True, AscendEngram=lambda *a: nn.Identity())

    def methods(name, selected):
        cls = classes[name]
        cls.decorator_list = []
        cls.bases = [ast.parse("nn.Module", mode="eval").body]
        cls.body = [f for f in cls.body if isinstance(f, ast.FunctionDef) and f.name in selected]
        if {f.name for f in cls.body} != set(selected):
            raise ValueError(f"Incompatible Ascend source for {name}")
        for f in cls.body:
            f.body = [s for s in f.body if not (isinstance(s, ast.ImportFrom)
                      and s.module == "vllm_ascend.ops.dsv41_deepgemm_mhc")]
        return cls

    fake_path = package/"attention/dsa_v41.py"
    fakes = [n for n in ast.parse(fake_path.read_text()).body if isinstance(n, ast.FunctionDef)
             and n.name in ("dsa_v41_forward_fake", "dsa_v41_write_kv_fake")]
    helper, = [n for n in tree.body if isinstance(n, ast.FunctionDef)
               and n.name == "_forward_decoder_layer_with_mhc"]
    replay = ast.parse((source.parent/"decoder_replay_layers.py").read_text())
    env.update(CUDAGraphMode=NS(NONE=0, FULL_DECODE_ONLY=1), logger=NS(info_once=lambda *a: None))
    tree.body = [*fakes, *(n for n in replay.body if getattr(n, "name", None) in
                         ("AscendDecoderReplayLayers", "make_decoder_replay")),
                 methods("DeepseekV41Model", ["_run_replay_layers"]),
                 methods("DeepseekV41Attention", ["forward", "write_kv"]),
                 methods("DeepseekV41MoE", ["forward_after_mega_mhc"]),
                 methods("DeepseekV41DecoderLayer", ["__init__", "hc_pre", "hc_post",
                         "_supports_mega_mhc", "_mega_mhc", "forward", "write_kv"]), helper]
    tree.body.insert(0, ast.parse("from __future__ import annotations").body[0])
    exec(compile(ast.fix_missing_locations(tree), str(source), "exec"), env)
    lib = torch.library.Library("vllm", "FRAGMENT")
    lib.define("dsa_v41_forward(Tensor hidden_states, Tensor(a!) output, str layer_name, Tensor? projected=None) -> ()")
    lib.impl("dsa_v41_forward", env["dsa_v41_forward_fake"], "Meta")

    lib.define("dsa_v41_write_kv(Tensor hidden_states, Tensor(a!) output, str layer_name) -> ()")
    lib.impl("dsa_v41_write_kv", env["dsa_v41_write_kv_fake"], "Meta")

    def attention(**kwargs):
        module = env["DeepseekV41Attention"]()
        module.v41_layer_name = kwargs["prefix"]
        module.v41_impl = NS(swa_prefix=kwargs["prefix"])
        return module

    def moe(**kwargs):
        module = moe_class()
        module.tp_size, module.is_sequence_parallel = 1, False
        backend = NS(mega_gate=options.enable_deepgemm_mega_gate or None)
        routed = NS(_deepgemm_mega_moe=backend, enable_npugraph_ex_static_kernel=False)
        module.experts = NS(routed_experts=routed, layer_name=kwargs["prefix"])
        return module

    moe_class = env["DeepseekV41MoE"]
    env["DeepseekV41MoE"] = moe
    layer = env["DeepseekV41DecoderLayer"]
    layer.attention_cls = staticmethod(attention)
    return env, lib


def probe(config, serve, ascend, npu):
    argv = shlex.split(serve.replace("\\\n", " "))
    def flag(name):
        return argv[argv.index("--"+name)+1]
    options = NS(**json.loads(flag("additional-config")))
    if not (options.enable_deepgemm_pod_w4a4 and flag("tensor-parallel-size") == "1"
            and flag("data-parallel-size") == "8" and "--enable-expert-parallel" in argv
            and int(flag("max-num-batched-tokens")) >= 8192):
        raise ValueError("Expected TP1 DP8 expert parallel POD W4A4 prefill")
    cfg = NS(**config["text_config"])
    cfg.rope_parameters = cfg.rope_scaling
    parallel = NS(prefill_context_parallel_size=1, use_sequence_parallel_moe=False)
    parallel.decode_context_parallel_size = parallel.pipeline_parallel_size = 1
    parallel.use_ubatching = False
    vcfg = NS(cache_config=NS(swa_bounded_replay="--swa-bounded-replay" in argv),
              quant_config=None, parallel_config=parallel, compilation_config=NS(cudagraph_mode=0),
              lora_config=None, speculative_config=None)
    schemas = {"npu.npu_rms_norm.default": dict(declaration=
               "npu::npu_rms_norm(Tensor input, Tensor gamma, float epsilon=1e-6) -> (Tensor, Tensor)")}
    bindings = (ascend/"csrc/torch_binding.cpp").read_text()
    for name in ("npu_hc_post", "npu_hc_pre_v3"):
        start = bindings.index('"'+name+'("')
        parts = bindings[start:bindings.index(");", start)]
        decl = ast.literal_eval("("+parts+")")
        schemas["_C_ascend."+name+".default"] = dict(declaration="_C_ascend::"+decl)
    libraries = load(ascend, npu, schemas)
    env, lib = decoder(ascend, options)
    layer, step = env["DeepseekV41DecoderLayer"], env["_forward_decoder_layer_with_mhc"]
    with torch.no_grad(), torch.device("meta"):
        layers = nn.ModuleList([layer(vcfg, prefix=f"layers.{i}", config=cfg)
                                for i in range(cfg.num_hidden_layers)])
        ids = torch.empty(8192, dtype=torch.int32)
        positions = torch.arange(8192)
        hidden = torch.empty(8192, cfg.hc_mult, cfg.hidden_size, dtype=torch.bfloat16)
        mix = torch.zeros(8192, cfg.hc_mult, dtype=torch.float32)
        mix[:, 0] = 1
        attention = None
        model = env["DeepseekV41Model"]()
        model.layers, model.config = layers, cfg
        model.start_layer, model.end_layer = 0, len(layers)
        model.use_sequence_parallel, model.aux_hidden_state_layers = False, ()
        replay = env["make_decoder_replay"](model, vcfg)
        end = model.decoder_replay_start if replay else len(layers)
        if replay:
            replay.num_actual_rows = min(ids.numel(), replay.window)
            replay.rows = torch.arange(ids.numel()-replay.num_actual_rows, ids.numel())
            replay.context_factory = nullcontext
        recorder = DispatchRecorder(layers)
        with recorder.layers(layers), recorder:
            for i in range(end):
                current = layers[i]
                following = layers[i+1] if i+1 < end else None
                hidden, mix, attention = step(current, following, positions, hidden, mix, ids, attention)
            if replay:
                replay(hidden, mix, positions, ids)
    for n in recorder.graph_nodes:
        n["origin"] = "cpu_decoder_meta"
        if "dispatch_id" in n and "layer" not in n:
            n["scope_label"] = recorder.records[n["dispatch_id"]]["layer"]
    run = dict(nodes=recorder.graph_nodes, tokens=8192, ep=8)
    trace = cpu_trace(dict(model="DSV4.1 Flash · decoder only · partial", phase="prefill", runs=[run]))
    trace.update(scope="partial decoder only", pod_requested=True, pod_executed=False,
                 omitted=["ModelRunner", "KV metadata", "Engram compute", "attention internals",
                          "POD compute", "embedding and output head"])
    return trace


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "serve", "ascend", "npu", "output"):
        parser.add_argument("--"+key, type=Path, required=True)
    args = parser.parse_args()
    result = probe(json.loads(args.config.read_bytes()), args.serve.read_text(), args.ascend, args.npu)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result))
