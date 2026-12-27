# FeMoCo76o113e search and certification

## Interpretation

An official score requires a passing call to Google's unchanged `dfthcsos.verify.verify`. The two norms must each be at most 0.020 Ha. The score uses the angles recovered from the compiled circuits. The target shape has 1,092 rows, 69 high-address banks and 404 charged qubits. `SpinFreeData_V1` charges 6,658 Toffolis before the two loader passes. At an assumed effective normalization of 46.865, 2,850 CCX per pass would cost 233,979,698.68. Reaching 233 million at that normalization requires 2,824 CCX per pass or fewer.

The optimizer starts with the published numerical table and the official integral cache. No external circuit or archived plan enters synthesis. The eight-group fit redistributes omitted squares through nonnegative projection into the retained frames. The continuous search optimizes unit vectors and squared real coefficients. An unrestricted warm start was also tested separately. The six-shape search is local and finite. The numerical results do not establish a global optimum.

## Rounding and relations

The Givens chart uses a binomial tree. A rotation follows the most recent rotation that wrote its parent. Within that partial order the next legal rotation with highest cumulative sensitivity is selected. This preserves sibling order. The first six batches account for 79.194% of the measured sensitivity at the primary cone fit.

The aggressive schedule uses 0, 0, 0, 2, 4, 5, 10, 10, 10, 12, 12, 13, 14, 14, 14 masks. At each bit level the code search uses 32 possible values of a five-slot batch and solves the chain by dynamic programming for fixed high and low functions. Each chosen parity of a loader difference must equal the XOR of functions of the bottom four selection bits and the remaining selection bits. The signed range is −32 through 31 modulo 128.

The stable GPU run uses 33 stages of angle pinning and refits with an exact double-precision acceptance check. At selected stages it applies the upstream StageLM Gauss–Newton operator with inexact, bounded conjugate-gradient solves. It stores integer word indices directly, including zero-amplitude subtrees. Earlier runs with failed stability or grid checks are excluded. The short neighboring-shape screen uses 17 stages without imposed codes. Those schedules and budgets differ, so their difference cannot measure the causal effect of the codes alone.

## Fixed-word lower bound

Let G be the packed target in the orthonormal symmetric pair basis. P has one row per two-body vector, the packed outer product of that vector with itself. For any choice of coefficients and copy count the representable matrix is Pᵀ Z P, with positive semidefinite block-diagonal Z. Let Q be an orthonormal basis containing the range of Pᵀ. The map G ↦ Q(QᵀGQ)Qᵀ is an orthogonal projector for the Frobenius inner product. Every representable matrix lies in its image. Thus

    error_2 ≥ ‖G − Q(QᵀGQ)Qᵀ‖_F.

This bound holds even if the group and positive-semidefinite constraints on Z are removed. A second check in `witness.py` constructs a dual matrix Y satisfying Qᵣ Y Qᵣᵀ ≼ 0 for each orthonormal row frame Qᵣ. Then ⟨Y,G⟩ / ‖Y‖_F is also a lower bound. Only the larger of the two bounds is used. Calculations use float64 and report the residual projection leakage, without interval arithmetic. The bounds apply to a fixed table. They impose no restriction on alternative Givens words.

## Circuit construction and proof

`build.py` builds an Apache-2.0 classical plan synthesizer from the local source revision in NOTICE. Its 4+7 address split uses a six-output grouping, verified linear matroid parity on a bounded search of relation spaces and an option disabling word-register wires. `emit.py` creates fresh KMB circuits. A multi-target product is computed into one clean scratch qubit, fanned out, measured with HMR and phase-corrected by a conditional CZ on the two original controls. This extra scratch qubit is charged.

The checker reloads each KMB. It tracks all 2,048 selection states in parallel and gives each of the 35 incoming word qubits an independent formal variable. It rejects every word-register control, word measurement, rotation and unsupported instruction. It compares all valid-address deltas with the table. On unused addresses it permits a fixed XOR translation. For every address it requires unchanged selection, restored scratch, the identity linear map on the 35 formal variables and a zero coefficient for every individual measurement sign. These checks cover all incoming words and all measurement outcomes without sampling.

## Replay

Run `bash replay.sh` in a fresh copy under the same VQCC root, or select a stage listed in that script. The environment uses the available local PyTorch CUDA installation, one thread per numerical library, and affinity to three CPU cores. The official simulator is loaded from the packaged kickmix directory. GPU retraining can vary numerically. To replay the archived tables exactly, use the saved factorization and plan inputs with the loaders and verify stages. `audit.py` checks per-file hashes, canonical SHA-256, independent seeds, the 16-file archive when present, and consistency of the official scores. The failed families have no finite official score and are excluded from submission archives.

