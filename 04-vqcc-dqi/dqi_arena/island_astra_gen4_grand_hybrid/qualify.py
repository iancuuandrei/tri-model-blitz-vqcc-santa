# SPDX-License-Identifier: Apache-2.0
"""Unit, scaled, smoke and adversarial checks before the official CLI."""

import argparse
import gc
import json
from pathlib import Path
import unittest
from build import compile_circuit, STEMS, VARIANTS
from scaled import execute
from stress import stress, load_circuit
from depth import run
from internal import targeted
from interior_probes import probe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=VARIANTS, default="rotating")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reuse", action="store_true", help="Test the existing KMB.")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    stem = STEMS[args.variant]
    engine = VARIANTS[args.variant]

    def save(name, value):
        data = json.dumps(value, indent=2)
        print(name, data, flush=True)
        (args.out / name).write_text(data + "\n")

    tests = unittest.defaultTestLoader.discover("tests")
    if not unittest.TextTestRunner(verbosity=2).run(tests).wasSuccessful():
        raise SystemExit(1)
    reduced = [execute(m, t, 4096, 51521, engine=engine) for m, t in [(4, 3), (6, 5)]]
    save("scaled.json", reduced)
    assert not any(c["failures"] for c in reduced)
    path = args.out / (stem + ".kmb")
    if not args.reuse:
        data, info = compile_circuit(engine)
        save(stem + ".build.json", info)
        path.write_bytes(data)
        del data
        gc.collect()
    c, sha = load_circuit(path)
    smoke = dict(sha256=sha, **execute(12, 35, 64, 51521, c))
    save("smoke.json", smoke)
    assert not smoke["failures"]
    save("interior.json", probe(c, sha))
    save("stress.json", stress(c, sha))
    save("depth.json", [run(c, sha, reverse=rev) for rev in (False, True)])
    save("internal_gaps.json", targeted(c, sha))


if __name__ == "__main__":
    main()
