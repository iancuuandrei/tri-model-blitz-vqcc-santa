# Inverse square root on 36 qubits

This Apache-2.0 Python generator builds a Kickmix phase oracle for the 22-bit input x, with legal values 1 through 3,133,452. The source archive has no circuit input, gate dump, solver dependency or network step. The parent is Astra #69. Its credits and license notices are preserved.

## Build and verify

Extract to a new directory. Use CPython 3.13 and NumPy 2.5.5. Run the following in that directory.

    python -I -B check.py

The launcher disables CUDA, bounds CPU numerical libraries to one thread and runs each check in a fresh process. It verifies the manifest, rebuilds the circuit using exact arithmetic, counts the final instructions by stage and verifies the expected hashes in expected.sha256. It also checks the product programs, small inputs and dyadic boundaries.

The standalone build steps are available individually.

    python -B rebuild.py manifest
    python -B build.py
    python -B ledger.py output
    python -B rebuild.py

The distributable binary is output/invsqrt.kmb. Its SHA-256 digest is `226222579b40f7793bbccbb480f3523ce7a78620074c6a59531c28fa0f32ed62`.

## Stronger independent checks

With the external QHDL scripts directory set in QHDL_SCRIPTS, run the following command. The reader qhdl_bitsim.py and its local dependencies are external to this archive.

    python -I -B check.py --proof

The proof checks all 3,133,452 values in disjoint batches. It enumerates each combination of the three overflow measurement bits. The remaining repair outcomes are checked by local sign coefficients and equality of the computational state at branch rejoins. The phase check independently reconstructs all physical rotation selectors and checks the signed modular 64-bit error and the clean output register. The final accounting walks the emitted text using exact rational probabilities.

In WSL, set VQCC_BASE to the local Google benchmark project. Set VQK_BINARY to the local vqk executable if needed. The following command checks the official Kickmix binary round trip and runs a single local vqk shot at every input.

    bash check.sh

This local pass and the 64-shot Google verifier exercise different sample counts. The verification receipts are separate from the generator.

## Implementation

- front.py and vendor/invsqrt_fc_narrow.py defer one DIV1 sign to the next inverse row and recycle restored low columns in DIV1 and DIV2.
- folded.py uses a shared overflow measurement. It can retire the next overflow sooner on one outcome. The second release is represented by distinct early and late measurement bits.
- The upper two cubic bits use their original products. In the folded magnitude code A B D, the low bit is A XOR B. This frees a workspace line during the fourth correction row. The exceptional pre-division addresses are pinned to the original arithmetic profile.
- idle.py accumulates 82 taps of live digits in the low numerator line before the row at shift zero. Each update uses X or CNOT and has an adjoint in the generated inverse. bm.py applies the least significant phase on the final sign before the output permutation.
- angles.py solves the 34 active equalities with rational arithmetic and rounds to integer ticks. The scale decoder in scale.py is refitted to the corrected digits, while its topology stays fixed.
- The final static circuit contains 22,391 operations and 1,236 measurement sites. Expected arithmetic is 1451.500000 Toffoli-like gates. Its 33 non-Clifford rotations and 1 direct T gate consume 236.337575434 additional equivalents. The exact expected-count score using the verifier's floating cost formula is 60762.152715633. Finite-shot scores fluctuate slightly.

The minimum unsigned slack is 56,665,877 ticks of size 2^-64 turns, first attained at x = 1,283,938. The maximum relative use of the tolerance is 0.999302816102 at x = 183.
