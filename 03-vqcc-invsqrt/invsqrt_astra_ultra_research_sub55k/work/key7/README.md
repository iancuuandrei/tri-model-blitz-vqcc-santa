# Astra #69 inverse square root

This Apache-2.0 generator emits a Q36 Kickmix phase oracle for n_p = 10 on x = 1 through 3,133,452. It derives rotation angles by exact elimination from input addresses and contains no KMB or KMX data. Grand-Fusion #56 is the parent. See NOTICE and LICENSES for provenance.

## Offline build

Extract into an empty directory. Use Python 3.13 with NumPy 2.5.5. From that directory run the following commands in order.

    python -B rebuild.py manifest
    python -B build.py
    python -B ledger.py output
    python -B rebuild.py
    python -B verify_logic.py
    python -B edges.py

The second digest check verifies output/invsqrt.kmb, output/invsqrt.kmx, output/parent.kmx and output/stages.json. The build does not use a solver or a previous circuit. The independent all-domain checks additionally require the external qhdl scripts directory in QHDL_SCRIPTS and the corresponding QHDL_WORK and QHDL_INVSQRT_REF_CACHE paths inside the extracted tree. Set CUDA_VISIBLE_DEVICES to an empty string and OPENBLAS_NUM_THREADS, MKL_NUM_THREADS and OMP_NUM_THREADS to 1.

    python -B branches.py output/invsqrt.kmx
    python -B proof_rewrites.py output
    python -B domain.py output
    python -B audit_cost.py output

In WSL the optional check.sh takes the benchmark directory in VQCC_BASE and runs the official binary-format round trip plus local native vqk on two threads. The optional second argument all adds the external qhdl activation sample check. The Google 64-shot verifier is separate. This release reports no official salts.

## Fusion

The input to MAIN remains three scale flags, seven divisor bits and twenty numerator bits. No change was made to normalisation, ROOT, CENTRE, DIV1, the pre-DIV2 code, the routing network or its stage costs.

* The changes to folded.py and vendor/invsqrt_fc_narrow.py can be used together on #56 without altering any numerical word. They save 6.75 expected products. The cubic substitutions preserve the price of their individual phase repairs and reduce the number of measurements.
* The faster tail in bm.py changes some outputs. Take numeric.py, angles.py, and the two POST constants in scale.py with it. The pre-DIV2 masks and formulas stay fixed. If the endpoint basis changes, regenerate its post predicates and the LP witness. The arithmetic saving in the tail is 2.5 products. Its more expensive rotations reduce the additional net saving to about 1.14 Toffoli equivalents.
* The supplied arithmetic checkers separately verify the lift on the full reachable set, the six affine reductions and all measured signs. The one-shot native run covers every x. It is not a 64-shot official verification.