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

The distributable binary is output/invsqrt.kmb. Its SHA-256 digest is `117e7a3cf778656e5daae008d2d74ba8dad7240b1767e4f47cc52e5254efbbf2`.

## Stronger independent checks

With the external QHDL scripts directory set in QHDL_SCRIPTS, run the following command. The reader qhdl_bitsim.py and its local dependencies are external to this archive.

    python -I -B check.py --proof

The proof checks all 3,133,452 values in disjoint batches. It enumerates each combination of the three overflow measurement bits. The remaining repair outcomes are checked by local sign coefficients and equality of the computational state at branch rejoins. The phase check independently reconstructs all physical rotation selectors and checks the signed modular 64-bit error and the clean output register. The final accounting walks the emitted text using exact rational probabilities.

In WSL, set VQCC_BASE to the local Google benchmark project. Set VQK_BINARY to the local vqk executable if needed. The following command checks the official Kickmix binary round trip and runs a single local vqk shot at every input.

    bash check.sh

This local pass and the 64-shot Google verifier exercise different sample counts. The verification receipts are separate from the generator.

## Implementation

- vendor/norm_root.py uses seven scale coordinates and seven records for the inverse shifts. The final low scale product is rebuilt with probability three quarters. The local sign checker explicitly enumerates a control measured within the last repair interval.
- front.py and vendor/invsqrt_fc_narrow.py defer one DIV1 sign to the next inverse row and recycle restored low columns in DIV1 and DIV2.
- The inverse of the first DIV2 row leaves three low carries alive. The scale decoder in scale.py consumes them in two phases and erases each by measurement while its controls are available. The arithmetic result is unchanged.
- folded.py uses a shared overflow measurement. It can retire the next overflow sooner on one outcome. The second release is represented by distinct early and late measurement bits.
- The upper two cubic bits use their original products. In the folded magnitude code A B D, the low bit is A XOR B. This frees a workspace line during the fourth correction row. The exceptional pre-division addresses are pinned to the original arithmetic profile.
- idle.py accumulates 78 taps of live digits in the low numerator line before the row at shift zero. Each update uses X or CNOT and has an adjoint in the generated inverse. bm.py applies the least significant phase on the final sign before the output permutation.
- angles.py solves the 34 active equalities with rational arithmetic and rounds to integer ticks. The endpoint decoder in scale.py uses two products and a conditioned cubic sign on the second branch.
- residue.py and folded.py reconstruct the missing carry and both high lift bits in one eight-product network. Its first projection adds U7 to folded digits 2, 3 and 4. A cofactor stays in the future sign wire through the low lift bit. verify_logic.py checks the expanded grid and domain.py checks the actual reachable inputs.
- The endpoint streams the zero residue class in two orders, retains the high scale predicate for restoration, and uses the lower-cost inverse q18 circuit in shear.py. These endpoint changes are from the Neon follow-up on #65.
- In endpoint.py, q18 is measured inside the w23 calculation. Two product features go to the spare wires. Their signs are paid when the missing inputs return. The inverse q19 calculation overwrites w22 and defers the last two signs until bm.py restores w22. These four-product programs were obtained by a separate finite search on the 48 reachable input combinations at each cut.
- In bm.py, the fourth quotient tail update uses the first discarded divisor digit. Removing the virtual low position saves one arithmetic product forward and 1.5 on the inverse. The selector taps, active phase rows and high-scale decoder are fitted to the revised word. The three smallest inputs retain the original normalization constants.
- The sixteenth DIV1 update rounds from its first discarded bit. The restored workspace retains the virtual input to update 14 across the four inverse updates. The digit parity and the two scale decoders reflect that change.
- Phase 11 now uses a parity of switch differences in the first shift permutation. The inverse shifts expose a different expression for the same masked parity on every affected input. This removes the special x=4 transvection in both directions. The DIV2 dividend on that input is now 131069. In folded.py the two incoming majorities of rows 3 and 1 are exchanged. This caps the partial eight-bit sum at 255 before introducing the next digit.
- The high quotient uses 24 residual bits on the way in and 23 on the way out. The discarded column supplies a third carry wire. Four small product programs switch between complement frames. Their cumulative XOR restores the signs owed by the endpoint. The w22 pivot itself pays two additional measurement signs. The idle-bit selector excludes the three earlier high values that are absent from this inverse. The signed phase, amplitude-free computational path and resource checks all run on the lowered circuit.

## Signed phase basis experiment, 29 December 2026

This build derives a new 33-angle basis by exact elimination on 34 inputs. Selected rotations run with complementary controls and negated angles. A complemented direct T and one constant S supply an offset of 1/8 turn. The division arithmetic comes from key13. The kmb digest identifies this experimental build. See the separate test receipts for coverage.

The router uses a simpler selector at bit 8 together with a different switch parity at bit 11. Measurement corrections on the return path use equivalent expressions on the reachable words.

The normalizer retains the recoded scale flag for inputs 4 to 15. CENTRE writes its top carry directly. DIV1 reserves one wire only on entry. FOLD_K consumes the flag without a fresh product.

The complete generator uses 36 qubits, 1422.0 expected products, 33 arbitrary rotations and one direct T. The expected score is 59791.839933474. Check the predicted 38,669,880 tick margin with the domain proof.
