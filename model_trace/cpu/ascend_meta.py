"""Load shape functions from trusted Ascend checkouts without the NPU runtime."""
import ast
import math
from pathlib import Path
import runpy
import subprocess
import tempfile
from types import SimpleNamespace

import torch


def python_meta(path):
    """Keep native function bodies and constants, skip device imports/registration."""
    tree = ast.parse(path.read_text())
    funcs, body = {}, []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            for decorator in node.decorator_list:
                if (isinstance(decorator, ast.Call) and isinstance(decorator.func, ast.Name)
                        and decorator.func.id == "impl" and len(decorator.args) >= 2
                        and isinstance(decorator.args[1], ast.Constant)
                        and getattr(decorator.args[0], "id", None) == "m"):
                    funcs[decorator.args[1].value] = node.name
            node.decorator_list = []
            body.append(node)
        elif isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "").isupper():
            if not any(isinstance(x, ast.Call) for x in ast.walk(node)):
                body.append(node)
    env = dict(torch=torch, math=math)
    tree.body = body
    exec(compile(ast.fix_missing_locations(tree), str(path), "exec",
                 flags=__import__("__future__").annotations.compiler_flag), env)
    types = env["TORCH_NPU_DTYPE_TO_STRING_MAP"]
    env["torch_npu"] = SimpleNamespace(**{name.split(".")[-1]: code for code, name in types.items()})
    return {op: env[key] for op, key in funcs.items()}


def cpp_meta(ascend):
    """Compile just the standalone ATen implementations, without CANN headers."""
    source = (ascend / "csrc/torch_binding_meta.cpp").read_text()
    start = source.index("at::Tensor construct_hc_post_output_tensor(")
    stop = source.index("std::tuple<at::Tensor, at::Tensor> npu_rms_norm_dynamic_quant_meta(", start)
    kv = source.index("void kv_compress_epilog_v2_meta(")
    body = source[start:stop] + source[kv:source.index("\n}", kv)+2]
    code = '#include <ATen/ATen.h>\n#include <torch/library.h>\nnamespace mt {\n' + body.replace("c10::string_view", "std::string_view") + '\n}\n'
    code += 'TORCH_LIBRARY_IMPL(_C_ascend, Meta, m) {\n'
    for name in ("npu_hc_post", "npu_hc_pre_v3", "inplace_partial_rotary_mul", "kv_compress_epilog_v2"):
        code += f' m.impl("{name}", &mt::{name}_meta);\n'
    root = Path(torch.__file__).parent
    with tempfile.TemporaryDirectory() as tmp:
        src, lib = Path(tmp)/"meta.cpp", Path(tmp)/"meta.so"
        src.write_text(code + '}\n')
        subprocess.run(["c++", "-std=c++20", "-shared", "-fPIC", "-I", str(root/"include"),
                        str(src), "-L", str(root/"lib"), "-ltorch_cpu", "-lc10",
                        "-o", str(lib)], check=True)
        torch.ops.load_library(str(lib))


def load(ascend, npu, schemas):
    ops = ascend / "vllm_ascend/ops"
    runpy.run_path(str(ops/"packaged_attention.py"))
    runpy.run_path(str(ops/"fused_moe/mega_mhc_moe.py"))
    # The real DeepGEMM provider is imported by the compute body only.
    path = ops/"dsv41_deepgemm_mhc.py"
    tree = ast.parse(path.read_text())
    tree.body = [n for n in tree.body if not isinstance(n, ast.ImportFrom)
                 or n.module != "vllm_ascend.ops.deepgemm"]
    exec(compile(tree, str(path), "exec"), {"__name__": "mt_mhc"})
    kernels = python_meta(npu/"op_plugin/meta/_meta_registrations.py")
    libraries = []
    for namespace in ("npu", "_C_ascend"):
        lib = torch.library.Library(namespace, "FRAGMENT")
        libraries.append(lib)
        for op, schema in schemas.items():
            if not op.startswith(namespace+"."):
                continue
            name = op.split(".")[1]
            if namespace == "npu" and name not in kernels:
                continue
            lib.define(schema["declaration"].split("::", 1)[1])
            if namespace == "npu":
                lib.impl(name, kernels[name], "Meta")
    cpp_meta(ascend)
    return libraries


def allocation_wrapper(path, name, launch):
    """Keep Python shape checks, allocations and views. Omit one external launch."""
    tree = ast.parse(path.read_text())
    fn, = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
    statement, = [s for s in fn.body if isinstance(s, ast.Expr) and isinstance(s.value, ast.Call)
                  and ast.unparse(s.value.func) == launch]
    fn.body.remove(statement)
    for node in ast.walk(fn):
        if isinstance(node, ast.Compare) and ast.unparse(node.left) == "x.device.type":
            for value in node.comparators:
                if isinstance(value, ast.Constant) and value.value == "npu":
                    value.value = "meta"
    tree.body = [fn]
    env = dict(torch=torch)
    exec(compile(tree, str(path), "exec"), env)
    return env[name]


def wrappers(ascend):
    pkg = ascend / "vllm_ascend"
    return {
        "native.vllm_ascend.ops.fused_inverse_rope_mxfp8_quant.fused_inverse_rope_mxfp8_quant":
            allocation_wrapper(pkg/"ops/fused_inverse_rope_mxfp8_quant.py",
                               "fused_inverse_rope_mxfp8_quant", "_load_kernel()"),
        "native.vllm_ascend.models.deepseek_v41.c2_projection.project":
            allocation_wrapper(pkg/"models/deepseek_v41/c2_projection.py", "project", "_backend().bf16_gemm_nt"),
    }
