# SPDX-License-Identifier: Apache-2.0
"""Load the production binary once for deterministic, non-scored probes."""

import json
from pathlib import Path
import stress
import interior_probes


def main():
    name = "dqi_gen3_zeroforney"
    c, digest = stress.load_circuit(name + ".kmb")
    meta = json.loads(Path(name + ".build.json").read_text())
    assert digest == meta["sha256"]
    assert c.num_qubits == meta["num_qubits"]
    assert c.operation_statistics().num_toffoli_like == meta["max_toffoli_count"]
    for path, report in [
        ("stress.json", stress.stress),
        ("interior.json", interior_probes.probe),
    ]:
        result = report(c, digest)
        Path(path).write_text(json.dumps(result, indent=2) + "\n")
        print(path, result.get("failures", ""), flush=True)


if __name__ == "__main__":
    main()
