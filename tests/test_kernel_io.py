import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from model_trace.graph.kernel_io import empty_output_contract, kernel_io


class KernelIOTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        tbe = self.root / "built-in/op_impl/ai_core/tbe"
        schema = tbe / "config/testchip/aic-ops-info-demo.json"
        binary = tbe / "kernel/config/testchip/demo/verify.json"
        for p in (schema, binary):
            p.parent.mkdir(parents=True)
        schema.write_text(json.dumps({"Verify": {"opFile": {"value": "verify"}}}))
        self.binary = binary
        self.variant = dict(inputs=[dict(dtype="int64", format="ND", paramType="required"),
                                    [dict(dtype="int32", format="ND", paramType="dynamic")]], outputs=[])
        self.binary.write_text(json.dumps(dict(binList=[self.variant])))
        self.row = dict(op="Verify", input=["1", "7", "7"], input_data_types=["INT64", "INT32", "INT32"],
                        input_formats=["ND"] * 3, output=None, output_formats=["N/A"], output_data_types=["N/A"])

    def prove(self, **changes):
        return empty_output_contract(dict(self.row, **changes), root=self.root, soc="TestChip2")

    def test_dynamic_inputs_and_explicit_zero_outputs(self):
        proof = self.prove()
        self.assertEqual(proof["output_count"], 0)
        self.assertEqual(proof["variants"], 1)
        self.assertEqual(len(proof["sha256"]), 64)
        self.assertIsNone(self.prove(input_formats=["ND", "ND", "NZ"]))
        self.assertIsNone(self.prove(input_data_types=["INT64", "INT64", "INT32"]))
        self.assertIsNone(self.prove(output=[""]))
        self.assertIsNone(self.prove(output_data_types=["FLOAT"]))
        self.assertIsNone(self.prove(op="Other"))

    def test_variant_disagreement_is_not_no_output(self):
        variants = [self.variant, dict(self.variant, outputs=[{"dtype": "float"}])]
        self.binary.write_text(json.dumps(dict(binList=variants)))
        self.assertIsNone(self.prove())

    def test_ttir_uses_parameter_order_and_only_used_pointers(self):
        ttir = dict(sha256="digest", accesses=[
            dict(arg="last", mode="w", depth=0), dict(arg="first", mode="r", depth=0),
            dict(arg="first", mode="w", depth=0)])
        call = dict(op_context=dict(source="triton", parameters=["first", "unused", "last"], ttir=ttir),
                    inputs=[dict(tensor=dict(shape=[n])) for n in (7, 5, 11)],
                    call=dict(args=[dict(edge=i) for i in range(3)]))
        io = kernel_io(self.row, call)
        self.assertEqual(io["input"], ["7"])
        self.assertEqual(io["output"], ["7", "11"])
        self.assertEqual(io["evidence"]["ports"]["first"]["mode"], "rw")
        self.assertIsNone(self.row["output"])
        ttir["accesses"][0]["depth"] = 1
        self.assertIsNone(kernel_io(self.row, call))
        ttir["accesses"][0]["depth"] = 0
        ttir["errors"] = ["unresolved"]
        self.assertIsNone(kernel_io(self.row, call))
