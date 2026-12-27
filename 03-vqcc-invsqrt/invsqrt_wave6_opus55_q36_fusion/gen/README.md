# VQCC inverse square root, n_p = 10

The preferred circuit uses **36 qubits**. A separate **35-qubit** implementation computes the same phase with more borrowed-wire operations. Both generators start from arithmetic and Boolean formulas under Apache-2.0. No external circuit is a build input. Neither score beats 62,965.17 or 58,597.44.

| Build | Official mean | Official worst | All-input vqk screen | Mean dynamic Toffolis | Official shots passed |
|---|---:|---:|---:|---:|---:|
| [Q36](output/invsqrt.kmb) | 73,194.58 | 73,194.60 | 73,194.87 | 1,797.5010 | 601,622,784 |
| [Q35](q35b/invsqrt.kmb) | 102,888.89 | 102,888.91 | 102,888.88 | 2,704.0007 | 601,622,784 |

Google's unmodified verifier passed all six runs, **1,203,245,568 shots** in total. Each run used 3,133,452 legal inputs, 64 shots per input and a distinct salt. The vqk screen used one outcome per input. [Results by salt](analysis/results.json) records the hashes, scores, shot counts and timings. In the evidence extraction, run `python -B receipts.py --official` to validate the results against the raw reports and binaries.

Both circuits use 33 fine rotations at a combined charge of 235.4319 and one direct T. The minimum integer slack is 62,523,662. [Every rotation signal and the final phase](analysis/widths.json) matched the arithmetic model on all inputs. The [isolated rebuild](analysis/rebuild.json) read a source archive containing no KMX or KMB files and reproduced both text forms and binaries byte for byte. The source-only archive omits circuits and run logs. Links to those files resolve in the evidence distribution.

The [angle certificate](ANGLE_PROOF.md) proves the maximum integer margin for the fixed 33 signals, with arbitrary orientation and phase offset. The [implementation note](METHOD.md) describes the folded scale, selective carry measurements, cost by stage, the six-bit divisor kernel and the eight-product bound for the full seven-variable-bit rows. [NOTICE](NOTICE) and [the upstream notices](LICENSES/NOTICE_generators) document provenance.

## Rebuild

The two text generators require Python with NumPy. They work offline from the source directory. Use a fresh extraction when comparing with archived receipts.

    python -B build.py
    python -B narrow35.py q35b

The first command writes output/invsqrt.kmx and the second writes q35b/invsqrt.kmx. Each also produces a raw parent for equivalence checking. A 25,000-case gate simulation checks the phase and restoration before either text is written.

Use the supplied WSL Python environment, the competition's unmodified kickmix module, the vqk executable and manwithacat's qhdl scripts for binary output and validation. The default installation is /mnt/d/tri-model-blitz/04-google-quantum-vqcc. VQCC_BASE can select the project under another arena root. The sibling 00-alphaevolve-arena subtree provides sota_infra/bin/vqk and research/sota_repos/manwithacat-tools/scripts. Run from an empty source extraction.

    bash reproduce.sh

This generates each width twice, checks the official binary round trip, compares both builds, verifies the pinned digests, runs the vqk and qhdl screens, checks the measurement identities on every input, audits the adder windows and independently checks the exact angle witnesses. To also run the three full official passes for each width, use

    bash reproduce.sh --official

The wrapper uses at most three CPUs and a 10 GiB per-process virtual address limit. The benchmark verifier receives 64 shots for each x and a batch size of 5,376, an exact divisor of 200,540,928. The script reuses a completed receipt only after checking its salt, circuit digest, dimensions and shot count. For fresh timings use an extraction containing source alone.

## Reproduce the calibration

The normal build uses the frozen integers. The optional search needs SciPy and HiGHS. The optional high-sign synthesis script early.py also needs PySAT. No solver is required to reproduce the compiled bytes.

    bash reproduce.sh --refit
    python -B certificate.py --build

The numerical solver can choose a different point on a flat optimum across library versions. The distributed fit is the one bound by [the expected digests](expected.sha256). The certificate checker itself recomputes rational cancellation with Python integers. The full-domain branch proof in branches.py uses qhdl BitSim independently of Google's seeded verifier.

## Output inventory

* [Q36 build](output/build.json) and [Q35 build](q35b/build.json) contain stage and adder counts, pressure and both circuit hashes.
* [Q36 measurement proof](output/measurement_proof.json) and [Q35 measurement proof](q35b/measurement_proof.json) account for every outcome in the runner's checked grammar.
* [Q36](output/alloutcome.json) and [Q35](q35b/alloutcome.json) qhdl reports compare the pre-simplification parent to the final text. There are no changed conditional gates in that rewrite. The sample comparison alone is insufficient to establish all-outcome correctness.
* [Q36](output/official/summary.json) and [Q35](q35b/official/summary.json) official directories hold the raw JSON, invocation records and per-width summary.
* [The rank and lifetime audit](analysis/audit.json) includes a [tested full seven-Toffoli row](analysis/row7.kmx) at d = 129+2v. This kernel uses six variable divisor bits. The two complete circuits use d = 257+2v and have seven-product tapered rows and eight-product full rows.

No Kaggle submissions or uploads are part of this package.

