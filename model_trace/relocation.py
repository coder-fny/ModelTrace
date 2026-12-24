"""Observe pointer publication, without reading arbitrary process memory."""
import ctypes
from contextlib import contextmanager
from unittest.mock import patch
from weakref import ref

import torch
from torch.utils.weak import WeakIdKeyDictionary


class Allocations:
    def __init__(self):
        self.device = {}
        self.host = {}
        self.tables = WeakIdKeyDictionary()
        self.used = {}

    def observe(self, tensor, ptr):
        if ptr and tensor.layout == torch.strided:
            self.device[ptr] = ref(tensor)

    def publish(self, table, addresses):
        if table.ndim != 1 or table.dtype not in (torch.int64, torch.uint64) or not addresses:
            return
        entries = []
        for address in addresses:
            if type(address) is not int:
                return
            target = self.device.get(address)
            if target is not None and target() is not None:
                entries.append((target, address))
                continue
            for region in self.host.values():
                base = region.get("base")
                if base and base <= address < base + region["size"]:
                    entries.append((region, address - base))
                    break
            else:
                return
        self.tables[table] = entries

    def resolve(self, params):
        targets, ranges, tables, regions = {}, [], {}, {}
        for arg, table in params.items():
            if not isinstance(table, torch.Tensor) or table not in self.tables:
                continue
            entries = self.tables[table]
            tensors, slots = [], []
            for source, value in entries:
                if isinstance(source, dict):
                    if not source.get("base"):
                        break
                    key = id(source)
                    if key not in regions:
                        regions[key] = len(ranges)
                        ranges.append(dict(kind="acl_host", size=source["size"], flags=source["flags"]))
                    slots.append(dict(region=regions[key], offset=value))
                else:
                    t = source()
                    if t is None or t.data_ptr() != value:
                        break
                    storage = t.untyped_storage()
                    slots.append(dict(target=len(tensors), offset=value - storage.data_ptr(),
                                      size=storage.nbytes()))
                    tensors.append(t)
            else:
                if tensors:
                    targets[arg] = tensors
                tables[arg] = slots
                self.used[id(table)] = (table, entries)
        return targets, dict(version=1, regions=ranges, tables=tables)

    def verify(self):
        """Check immutable pointer tables outside the profiler, before exporting."""
        for table, entries in self.used.values():
            expected = [src["base"] + value if isinstance(src, dict) else value
                        for src, value in entries]
            if table.tolist() != expected:
                raise ValueError("pointer table changed since publication")
        print("Verified pointer tables:", len(self.used), flush=True)

    def event(self, result, func, args):
        if result == 0:
            ptr = args[0].value
            if func.__name__ == "aclrtHostRegisterV2":
                self.host[ptr] = dict(size=int(args[1]), flags=int(args[2]))
            elif func.__name__ == "aclrtHostGetDevicePointer" and ptr in self.host:
                self.host[ptr]["base"] = ctypes.cast(args[1], ctypes.POINTER(ctypes.c_void_p))[0]
            elif func.__name__ == "aclrtHostUnregister":
                self.host.pop(ptr, {}).clear()
        return result


@contextmanager
def track():
    """Scope Python factory, data pointer and ctypes hooks to one worker."""
    # DeviceContext caches factory identities on first use. Build that cache
    # with the real factory so implicit-device tensors keep their native device.
    from torch.utils._device import _device_constructors
    _device_constructors()
    registry = Allocations()
    original_ptr, factory = torch.Tensor.data_ptr, torch.tensor
    get_symbol = ctypes.CDLL.__getattr__
    hooks = []

    def pointer(t):
        ptr = original_ptr(t)
        registry.observe(t, ptr)
        return ptr

    def tensor(*args, **kwargs):
        result = factory(*args, **kwargs)
        data = args[0] if args else kwargs.get("data")
        if isinstance(data, (tuple, list)):
            registry.publish(result, data)
        return result

    def lookup(lib, name):
        fn = get_symbol(lib, name)
        if name in ("aclrtHostRegisterV2", "aclrtHostGetDevicePointer", "aclrtHostUnregister") and not fn.errcheck:
            fn.errcheck = registry.event
            hooks.append(fn)
        return fn

    try:
        with patch.object(torch.Tensor, "data_ptr", pointer), patch.object(torch, "tensor", tensor), \
                patch.object(ctypes.CDLL, "__getattr__", lookup):
            yield registry
    finally:
        for fn in hooks:
            del fn.errcheck
