"""Evidence for kernel tensor boundaries, kept separate from the raw profiler row."""
from functools import lru_cache
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re


def _matches(slots, observed):
    # A dynamic input group may consume several contiguous tensor descriptors.
    offsets = {0}
    for slot in slots:
        item = slot[0] if isinstance(slot, list) and len(slot) == 1 else slot
        if not isinstance(item, dict) or item.get("paramType") not in ("dynamic", "required"):
            return False
        target = (item.get("dtype"), item.get("format"))
        ends = set()
        for start in offsets:
            for i in range(start, len(observed)):
                if observed[i] != target:
                    break
                ends.add(i + 1)
                if item["paramType"] != "dynamic":
                    break
        offsets = ends
    return len(observed) in offsets


@lru_cache(maxsize=4)
def _registry(root, soc):
    base = Path(root) / "built-in/op_impl/ai_core/tbe"
    folders = [p for p in (base / "kernel/config").iterdir()
               if p.is_dir() and (soc == p.name or
                   (soc.startswith(p.name) and re.fullmatch(r"[0-9]+[a-z]*", soc[len(p.name):])))]
    if len(folders) != 1:
        return {}
    folder, types = folders[0], {}
    for path in (base / "config" / folder.name).glob("*-ops-info*.json"):
        for op, schema in json.loads(path.read_bytes()).items():
            if not isinstance(schema, dict):
                continue
            stem = schema.get("opFile", {}).get("value", "")
            if (not re.fullmatch("[a-zA-Z0-9_]+", stem) or
                    any(re.fullmatch(r"output\d+", k) for k in schema)):
                continue
            types[op] = stem if op not in types else None
    return {op: (folder, stem) for op, stem in types.items() if stem}


@lru_cache(maxsize=256)
def _contract(root, soc, op, inputs):
    hit = _registry(root, soc).get(op)
    if hit is None:
        return None
    folder, stem = hit
    files = list(folder.rglob(stem + ".json"))
    if len(files) != 1:
        return None
    raw = files[0].read_bytes()
    variants = json.loads(raw).get("binList")
    if not variants or not all(v.get("outputs") == [] for v in variants):
        return None
    if not any(_matches(v.get("inputs", []), inputs) for v in variants):
        return None
    return dict(source="cann_opp", soc=soc, op=op, variants=len(variants),
                signature=[list(pair) for pair in inputs], output_count=0,
                sha256=hashlib.sha256(raw).hexdigest())


@lru_cache(maxsize=1)
def _soc_name():
    # Avoid importing the Python ACL runtime in a postprocessing process.
    soc = ctypes.CDLL("libascendcl.so").aclrtGetSocName
    soc.argtypes = []
    soc.restype = ctypes.c_char_p
    return soc().decode("ascii")


def empty_output_contract(row, *, root=None, soc=None):
    """Only an explicit zero-output contract can turn an absent CSV field into []."""
    if (row.get("output") is not None or not row.get("input") or not row.get("op")
            or row.get("output_data_types") != ["N/A"] or row.get("output_formats") != ["N/A"]):
        return None
    types, formats = row.get("input_data_types", []), row.get("input_formats", [])
    if len(types) != len(formats) or len(types) != len(row["input"]):
        return None
    root = root or os.getenv("ASCEND_OPP_PATH")
    if not root:
        return None
    try:
        soc = soc or _soc_name()
        signature = tuple((t.lower(), f) for t, f in zip(types, formats))
        return _contract(str(root), soc.lower(), row["op"], signature)
    except (ImportError, OSError, ValueError, RuntimeError, TypeError, AttributeError):
        return None


def kernel_io(row, call):
    ctx = call.get("op_context") or {}
    if ctx.get("source") != "triton":
        contract = empty_output_contract(row)
        if contract:
            return dict(input=row["input"], output=[], evidence=contract)
        return None

    ir = ctx.get("ttir") or {}
    if not ir.get("sha256") or ir.get("errors") or call.get("missing"):
        return None
    args = dict(zip(ctx["parameters"], call["call"]["args"]))
    modes = {}
    for access in ir.get("accesses", []):
        name = access["arg"]
        if access["depth"]:
            if "w" in access["mode"]:
                return None
            continue
        if not isinstance(args.get(name), dict) or "edge" not in args[name]:
            return None
        modes.setdefault(name, set()).update(access["mode"])
    if not modes or not any("w" in m for m in modes.values()):
        return None
    ports = {}
    for name, ref in args.items():
        if name in modes:
            shape = call["inputs"][ref["edge"]]["tensor"]["shape"]
            ports[name] = dict(shape=shape, mode="".join(sorted(modes[name])))
    def shapes(mode):
        return [",".join(map(str, p["shape"])) for p in ports.values() if mode in p["mode"]]
    return dict(input=shapes("r"), output=shapes("w"),
                evidence=dict(source="triton_ttir", sha256=ir["sha256"], ports=ports))
