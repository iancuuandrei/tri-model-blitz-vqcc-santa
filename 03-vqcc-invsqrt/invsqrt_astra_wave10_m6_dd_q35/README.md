# Direct-division compiler for the inverse square root benchmark

Build in a fresh directory with CPython 3.13, NumPy 2 and SciPy with HiGHS. The only required compiler inputs are the included Python sources. All files are Apache-2.0 with historical attribution in NOTICE and LICENSES. The official verifier, Kickmix, vqk and QHDL remain external test dependencies.

    python -B rebuild.py

This runs four complete builds, or supply any subset of the following folder names as arguments.

| Folder | Root bits | Width | Divider fractional bits | Design |
|---|---:|---:|---|---|
| output | 7 | 36 | 5, 2 | Lowest measured cost, parity on the updated word |
| direct6 | 6 | 35 | 5, 2 | Direct division of the negative centred residual |
| dd7 | 7 | 36 | 5, 1 | Requested fallback precision |
| dd6 | 6 | 35 | 5, 2 | Alternate rounding via complemented positive quotient |

For each build, the compiler recomputes 32- and 33-rotation LP fits over the complete domain. It regenerates the signed parity polynomial, both carry predictors, gate schedules, exponent classifiers, and affine and quadratic rewrites. The numerical fit written in tmp is session-local. Rebuild regenerates it unconditionally. Carry and digit formulas are executable XOR and AND expressions derived from the credited source lineage. Source includes no input answers, compiled gates, lookup table files, LP angles or generated solver caches.

The output directory contains the KMX and KMB submission formats, the unreduced parent KMX, the adder ledger in build.json, and the final post-rewrite count in stages.json. The top-level rebuild_receipt.json records digests, versions and elapsed times. Compare both formats with the supplied external SHA256SUMS.txt.

## Reproduce the tests

    python -B arithmetic.py
    python -B blueprint.py
    python -B stress.py 7 60 71 6
    bash verify.sh output direct6 dd7 dd6

The first two commands audit the proposed unwrapped formula and probe the signed physical windows. The third is a circuit diagnostic on an edge-case and random sample. The fourth uses the local Linux competition installation and writes evidence inside this directory. The shell scripts honor VQCC_BASE and otherwise use /mnt/d/tri-model-blitz/04-google-quantum-vqcc. They expect its supplied Python virtual environment and the adjacent arena installation of vqk and the unmodified QHDL checks. They use two CPUs and a virtual address ceiling below four GiB. Resource use of rebuild alone can be limited by sourcing env.sh first and calling "$py" -B rebuild.py.

The structural branch proof enumerates assignments per closed conditional interval, verifies every remaining measurement sign symbolically across all input bit planes, and checks that every interval rejoins. The independent QHDL activation test compares parent and child on disjoint batches with activating samples and two random plans. The two tests have different coverage. The complete input check validates the phase word and all rotation controls in addition to the data and scratch wires.

The conditional official runner certify.py requires matching clean-rebuild files, the pinned official engine and verifier, and established local passes. It exits without a salt run when the measured score is at or above 62,965.17. None of the four builds crossed that threshold. No upload step is included.
