"""Explicit native registrations shared by CPU Forward and per-call Meta checks."""
from importlib import import_module
from pathlib import Path


def add_options(parser, *, forward=True):
    if forward:
        parser.add_argument("--model", type=Path, required=True)
        parser.add_argument("--tokens", "--batch-size", type=int, nargs="+", default=[4])
        parser.add_argument("--ep", type=int, nargs="+", default=[1])
        parser.add_argument("--rank", type=int, default=0)
        parser.add_argument("--context", type=int)
        parser.add_argument("--phase", choices=["decode", "prefill"], default="decode",
                            help="Tokens per prompt (prefill) or single-token requests (decode)")
    parser.add_argument("--meta-library", action="append", default=[], type=Path,
                        help="Trusted native dispatcher library to load (repeatable)")
    parser.add_argument("--meta-module", action="append", default=[],
                        help="Trusted installed Fake/Meta registration module (repeatable)")


def register_native(args):
    import torch
    for library in args.meta_library:
        torch.ops.load_library(str(library.resolve(strict=True)))
    for module in args.meta_module:
        import_module(module)


def resolve(op):
    import torch
    # Exact overload only. A Python function with a similar name may have a different ABI.
    parts = op.split(".")
    if len(parts) != 3 or parts[0] in ("native", "triton"):
        return None
    namespace, name, overload = parts
    packet = getattr(getattr(torch.ops, namespace), name, None)
    return getattr(packet, overload, None)
