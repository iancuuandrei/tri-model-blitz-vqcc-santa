# SPDX-License-Identifier: Apache-2.0
"""Validate the shipped circuit and receipts independently of the generator CLI."""

import unittest
from evidence import ROOT, digest, read, validate


class Certificate(unittest.TestCase):
    def test_artifacts(self):
        build, receipt, baseline, _, _, _, _ = validate()
        result = read("results_dqi_gen3.json")
        for key, value in receipt.items():
            self.assertEqual(value, result[key], key)
        self.assertEqual(receipt["verified_shots"], 102400)
        self.assertEqual(receipt["value_errors"] + receipt["phase_errors"], result["failure_count"])
        self.assertEqual(receipt["num_qubits"], 1345)
        self.assertEqual(receipt["toffoli_count"], 397899)
        self.assertAlmostEqual(
            result["speedup_vs_google"], baseline["score"] / receipt["score"], places=12
        )
        self.assertEqual(build["by_stage"]["zero Forney"], 45045)
        for filename, recorded in result["source_sha256"].items():
            self.assertEqual(digest(ROOT / filename), recorded, filename)


if __name__ == "__main__":
    unittest.main()
