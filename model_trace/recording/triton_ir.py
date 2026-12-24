"""Static may-access analysis of the named, inlined TTIR emitted by Triton Ascend."""
import hashlib
import re
from functools import lru_cache

SSA = r"%[\w.$-]+(?:#\d+)?"
FORWARD = set("""
tt.addptr tt.splat tt.broadcast tt.expand_dims tt.bitcast tt.reshape tt.trans
tt.advance tt.make_tensor_ptr tt.int_to_ptr tt.ptr_to_int arith.index_cast
arith.extsi arith.extui arith.trunci arith.bitcast tensor.expand_shape tensor.collapse_shape
""".split())
MEMORY = {"tt.load": "r", "tt.store": "w", "tt.atomic_rmw": "rw", "tt.atomic_cas": "rw"}


@lru_cache(maxsize=256)
def analyze(ir, parameters):
    """Resolve address operands only. The offset, mask and stored value are not aliases."""
    roots, accesses, errors = {}, [], []
    headers = 0
    for line_no, line in enumerate(ir.splitlines(), 1):
        line = line.partition("//")[0].strip()
        if line.startswith("tt.func "):
            headers += 1
            for formal, loc in re.findall(
                    rf'({SSA}):\s*!tt\.ptr<[^>]+>[^,%]*?(?:loc\("(\w+)"|(?=,|\)))', line):
                name = loc or formal[1:]
                if name in parameters:
                    roots[formal] = {(name, 0)}
            continue
        match = re.match(rf'(?:({SSA})(?::\d+)?\s*=\s*)?"?([\w.]+)"?\s*(.*)', line)
        if not match:
            continue
        dest, op, rest = match.groups()
        args = re.findall(SSA, rest.partition(" : ")[0])
        base = roots.get(args[0]) if args else None
        if op in MEMORY:
            if not base:
                errors.append(f"{line_no}: unresolved {op}")
                continue
            for name, depth in sorted(base):
                accesses.append(dict(line=line_no, op=op, arg=name, depth=depth, mode=MEMORY[op]))
            if dest and op == "tt.load":
                roots[dest] = {(name, depth + 1) for name, depth in base}
        elif op in FORWARD and base:
            roots[dest] = base
        elif op == "arith.select" and len(args) == 3 and all(a in roots for a in args[1:]):
            roots[dest] = roots[args[1]] | roots[args[2]]
        elif op in {"tt.call", "func.call", "tt.extern_elementwise", "tt.elementwise_inline_asm"} or (
                op.startswith("tt.") and any(k in op for k in ("load", "store", "atomic", "scatter", "gather"))
                and op != "tt.gather"):
            errors.append(f"{line_no}: unsupported {op}")
    if headers != 1 or not accesses:
        errors.append("expected one inlined tt.func with memory operations")
    return dict(sha256=hashlib.sha256(ir.encode()).hexdigest(), accesses=accesses, errors=errors)
