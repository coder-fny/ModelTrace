"""Opt-in snapshots of bounded control inputs at the dispatcher boundary."""
import base64
import hashlib
import json
import zlib

import torch


# Metadata-only operations need sizes and strides, not the full backing
# cache. Snapshot their resulting view when a subsequent operator reads it.
VIEW_OPS = frozenset("slice select view squeeze unsqueeze alias detach expand unbind chunk split_with_sizes t".split())


class ControlCapture:
    def __init__(self, per_tensor=4 << 20, budget=512 << 20):
        self.limit, self.remaining = per_tensor, budget
        self.pending = []
        self._saved = {}
        self.reused = 0

    def invalidate(self):
        self._saved.clear()

    def discard_output(self, edge):
        edge.pop("control_skipped", None)
        for i in range(len(self.pending)-1, -1, -1):
            item, value = self.pending[i]
            if item is edge:
                # Triton edges have no schema argument, so are never cached.
                self.pending.pop(i)
                self.remaining += value.numel() * value.element_size()
                break

    @staticmethod
    def view_key(meta, writer):
        # Storage IDs are unique for the capture, even after allocator reuse.
        if meta.get("storage_id") is None or meta.get("stride") is None:
            return None
        return (meta["storage_id"], writer, meta["dtype"], meta["storage_offset"],
                tuple(meta["shape"]), tuple(meta["stride"]))

    def observe(self, edge, tensor, arg, op="", *, writer=None):
        edge["device_type"] = tensor.device.type
        if tensor.device.type == "cpu" and tensor.is_pinned():
            edge["pinned"] = True
        if op.startswith("aten.") and op.split(".")[1] in VIEW_OPS:
            return
        name = arg.name if arg else ""
        if tensor.dtype not in (torch.int16, torch.int32, torch.int64, torch.bool) and not (
                tensor.dtype in (torch.int8, torch.uint8) and
                any(k in name for k in ("mask", "index", "indices", "metadata"))):
            return
        if arg and arg.is_out:
            return
        key = None
        if (tensor.device.type == "npu" and arg is not None
                and not (arg.alias_info and arg.alias_info.is_write)
                and not tensor.is_neg() and not tensor.is_conj()):
            key = self.view_key(edge["tensor"], writer)
            if key is not None and not tensor.is_inference():
                key += (tensor._version,)
            if key is not None and key in self._saved:
                self.pending.append((edge, self._saved[key]))
                self.reused += 1
                return
        size = tensor.numel() * tensor.element_size()
        if size > min(self.limit, self.remaining) or tensor.layout != torch.strided:
            edge["control_skipped"] = "size_or_layout"
            return
        # Snapshot before in-place mutation or reuse of a workspace. Serialize
        # only after profiling, and exclude the copy from the device view.
        with torch.profiler.record_function("MTControl/snapshot"):
            saved = tensor.detach().clone(memory_format=torch.contiguous_format)
        if key is not None:
            self._saved[key] = saved
        self.pending.append((edge, saved))
        self.remaining -= size

    def export(self, path):
        blobs = {}
        keys = {}
        for edge, value in self.pending:
            if id(value) in keys:
                edge["control_id"] = keys[id(value)]
                continue
            raw = value.cpu().numpy().tobytes()
            key = hashlib.sha256(raw).hexdigest()
            edge["control_id"] = keys[id(value)] = key
            if key not in blobs:
                blobs[key] = base64.b64encode(zlib.compress(raw, 1)).decode("ascii")
        path.write_text(json.dumps(dict(version=1, encoding="zlib+base64", blobs=blobs)))
        print("Control inputs:", len(self.pending), "unique payloads:", len(blobs))
        print("Control snapshots:", len(keys), "reused:", self.reused)
        self.pending.clear()
        self.invalidate()
