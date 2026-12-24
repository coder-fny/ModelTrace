import unittest

from model_trace.recording.triton_ir import analyze


class TritonIRTest(unittest.TestCase):
    def parse(self, body):
        header = 'tt.func public @f(%arg0: !tt.ptr<i64> loc("addresses"(#loc)), %data: !tt.ptr<i32>) {'
        return analyze(header + "\n" + body + "\n}", ("addresses", "data"))

    def test_pointer_array_mask_and_offsets(self):
        result = self.parse("""
            %i = tt.load %data
            %addr = tt.addptr %arg0, %i
            %bits = tt.load %addr
            %base = tt.int_to_ptr %bits
            %vec = tt.splat %base
            %dst = tt.addptr %vec, %i
            tt.store %dst, %i, %mask
        """)
        self.assertFalse(result["errors"])
        self.assertEqual([(a["arg"], a["depth"], a["mode"]) for a in result["accesses"]],
                         [("data", 0, "r"), ("addresses", 0, "r"), ("addresses", 1, "w")])

    def test_select_atomic(self):
        result = self.parse("%ptr = arith.select %cond, %arg0, %data\n%v = tt.atomic_rmw add, %ptr, %x")
        self.assertEqual([(a["arg"], a["mode"]) for a in result["accesses"]],
                         [("addresses", "rw"), ("data", "rw")])

    def test_partial_analysis_is_incomplete(self):
        for op in ["tt.store %unknown, %data", "tt.call @other(%data)", "tt.descriptor_store %data"]:
            self.assertTrue(self.parse("%x = tt.load %data\n" + op)["errors"])
