# Inverse-square-root phase research for n_p = 10

The best full circuit built in this directory scored **68,881.0871** on average under Google's unmodified local verifier. It misses both 55,000 and 48,000, and is higher than the supplied 58,597.44 comparison. No leaderboard submission was made.

All three salts passed 3,133,452 legal inputs with 64 shots each, for 601,622,784 successful shots in total. The individual scores were 68,881.0876, 68,881.0777 and 68,881.0961. The independent single-outcome vqk screen scored 68,881.1040. The expected gate schedule spends 641 Toffolis on the way in, 743 on restoration and 146.5 on the complete phase endpoint including its own cleanup. The expected synthesis charge is 235.4319, plus 0.25 for the direct T.

The circuit has 39 qubits, 19,358 operations, expected 1,530.5 Toffoli-like gates, 33 arbitrary rotations and one direct T. The worst error used 0.99849764593 of tolerance at x=698. At fixed width and angle margin the mean Toffoli count would need to be below 1,174.575 to beat 55,000. The generator is an Apache-2.0 derivative of the local arithmetic implementation described in NOTICE. Its cost still includes a continued square root and two subsequent divisions.

The binary SHA-256 is 771f17196338c86eb91064bb84f488ecd9454af6927cfb29c34bc085eeb16e63.

## What the experiments established

* An exact 22-wire normalization permutation works on the whole domain. At 696 Toffolis per direction it is expensive. With 29, 30 and 32 qubits at peak the alternative encoders cost 69 + 69, 62 + 63 and 53 + 53, respectively. Each output stores the mantissa and exponent on 22 wires with every other wire clean. A downstream divider still needs the scale and the low data.
* A signed carry-save phase primitive saved nine products per local operation but required seven more arbitrary rotations and two more qubits. All 262,144 local assignments passed.
* At least 16 products in each direction are needed to fuse two complete binary division rows at one actual local state boundary. A degree-17 parity witness holds on reachable input states. The proof does not cover a divider with a changed redundant representation.
* The eight-bit root, signed odd reciprocal multiplication, ten-bit square and single 26-row division passed the numerical screen. Its direct gate schedule was much too wide at 182 qubits with 2,587.5 total Toffolis for the 13-fractional-bit option.
* An independent head phase shortens division to 19, 18 or 17 rows for seven, eight or nine variable root bits. The fitted seven-bit variant uses a Chebyshev slope correction and needs 29 internal precision bits in the tested sweep. The calibrated eight-bit split went from 33 failures to zero without changing the product count. These experiments include emitted forward and reverse schedules plus routing. Their reported scores are estimates from all-input integer arithmetic and exact schedule costs, without official certification.

The derivations, assumptions, and limitations are in METHOD.md. Full search records are in analysis. They include failed cases. The circuit used for verification was chosen from the complete schedules in candidates.json.

## Verification and reproduction

Two builds gave the same text and binary bytes. The local qhdl comparison passed on the zero branch, two random branches and both activation targets for every input, with no skipped or uncovered targets. A separate grammar-restricted argument checked all 1,230 measurement variables, including 78 conditional intervals, on the full domain. The evidence archive records each invocation, the raw verifier outputs and the final totals under output/official/.

Extract source.zip to an empty directory on Windows. The standard installation uses the native win_gpu_venv for modeling and solver work. Set QHDL_SCRIPTS to the native Windows directory containing qhdl_bitsim.py and qhdl_alloutcome.py if the source is outside the arena's sota_strike folder. The supplied WSL installation under /mnt/d/tri-model-blitz provides the Google runtime, unmodified verifier and vqk. The external dependencies are not included. The frozen generator itself requires Python and NumPy, and uses no circuit file as an input.

    .\reproduce.ps1
    .\reproduce.ps1 -Research
    .\reproduce.ps1 -Official

The first command builds the frozen design, writes the binary with the supplied Kickmix runtime, runs vqk with two threads, compares a second build and executes the two native measurement checks. The research switch also runs all current numerical experiments, HiGHS head optimization, Boolean search and schedule enumeration. The official switch runs three independent salts with 64 shots per x and two workers, reusing validated receipts for the same circuit if present. The wrapper limits the virtual memory of the verifier and each worker to 960 MiB and restricts affinity to two CPUs. The official scripts and engine are hash-pinned.

The optional earlier angle and Boolean regeneration programs are included. The build reads the supplied angle data and small formulas directly. The original PySAT scripts use python-sat and the optional LP scripts require SciPy. They are separate from the current numerical sweep. No external netlist, previously generated KMB or credential is needed to generate the text.

The evidence distribution contains output/invsqrt.kmb, raw and simplified text, build and verification records, the packed normalization primitives, and source.zip. The isolated rebuild in release.py extracts the source archive, confirms that it contains no KMB or KMX files, regenerates and checks the circuit bytes and runs vqk on the rebuilt binary. See the accompanying SHA-256 files for distribution integrity.
