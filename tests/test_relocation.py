import ctypes
from types import SimpleNamespace
import unittest

import torch

from model_trace.recording.relocation import Allocations, track


class AllocationTest(unittest.TestCase):
    def test_factory_device_and_restore(self):
        from torch.utils._device import _device_constructors
        _device_constructors.cache_clear()
        factory = torch.tensor
        with track(), torch.device("meta"):
            self.assertEqual(torch.tensor([1]).device.type, "meta")
        self.assertIs(torch.tensor, factory)

    def test_alias_offsets_and_mutation(self):
        with track() as tracker:
            base = torch.arange(10)
            tail = base[2:]
            table = torch.tensor([base.data_ptr(), tail.data_ptr(), tail.data_ptr()])
            targets, plan = tracker.resolve(dict(arbitrary=table))
            self.assertIs(targets["arbitrary"][1], tail)
            self.assertEqual([v["offset"] for v in plan["tables"]["arbitrary"]], [0, 16, 16])
            tracker.verify()
            table.zero_()
            with self.assertRaisesRegex(ValueError, "changed"):
                tracker.verify()

    def test_mapped_offsets_and_unregister(self):
        tracker = Allocations()
        ptr = ctypes.c_void_p(1000)
        device = ctypes.c_void_p(2000)

        def event(name, *args):
            tracker.event(0, SimpleNamespace(__name__=name), (ptr, *args))

        event("aclrtHostRegisterV2", 128, 2)
        event("aclrtHostGetDevicePointer", ctypes.byref(device), 0)
        table = torch.tensor([2000, 2127])
        tracker.publish(table, table.tolist())
        _, plan = tracker.resolve(dict(data=table))
        self.assertEqual(plan["regions"], [dict(kind="acl_host", size=128, flags=2)])
        self.assertEqual(plan["tables"]["data"][1], dict(region=0, offset=127))
        self.assertNotIn("2000", str(plan))
        event("aclrtHostUnregister")
        self.assertFalse(tracker.resolve(dict(data=table))[1]["tables"])
