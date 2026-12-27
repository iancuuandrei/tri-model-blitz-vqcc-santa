# Inverse square root on 36 qubits

Astra 57, compact exponent variant. This is a local engineering result for n_p = 10. The full-domain vqk screen scored 61,406.664865527884 using one measurement shot per input. The analytic expectation is 61,406.69007223282. The Google multi-salt verifier has not run on this artifact.

## Build offline

Extract source.zip into a fresh directory. Use CPython 3.13 with NumPy 2 installed in the interpreter environment. Run the following in that directory.

    python -I -B rebuild.py

The launcher checks the extracted source manifest, verifies the Boolean witnesses, regenerates the circuit, attributes every product, and checks the four expected output digests. It needs no network, external lookup tables, phase caches or compiled circuit. The independent binary writer encodes the text from the current build. Use the same command with --check to validate the existing files.

## Validate

The optional independent checks use the external competition installation and QHDL scripts. Set QHDL_SCRIPTS to the directory containing qhdl_bitsim.py. Use a single BLAS thread for Python. From an extracted, built tree run the following.

    python -B proof_rewrites.py output
    python -B branches.py output/invsqrt.kmx
    python -B domain.py output
    python -B audit_cost.py output

In WSL set VQCC_BASE to the benchmark project, with the arena installation adjacent. Run the following on two allowed CPUs.

    taskset -c 10,12 bash check.sh output all

This uses Kickmix for binary round-trip, vqk with --threads 2 for the exhaustive input screen, and QHDL for sampled activation equivalence. The structural all-outcome proof is separate. The verifier and test tools are external. No upload step is included.

## Exponent recovery

The 3-bit saturated exponent entering MAIN stores min(k,7). An additional two-bit code is carried in the first division output. At the endpoint let e denote k at least 7, g denote k at least 8, and Q1 and Q2 the two fitted predicates. On the endpoint care set g = e Q1 Q2. Measure e after computing e1 = e Q1, write g directly to the returned line and measure e1. Its phase coefficient equals g XOR ([k=7] Q1).

The first barrel step already exposes [k=7]. On that branch each group (u,v,x,y) has become (y,u,x XOR u,y XOR v). The generator pulls both affine factors of Q1 through this fixed map. One conditional CCZ and Clifford signs repay the remaining coefficient. The exponent classifier drops from 11.5 to 10 expected products, while the router gains 0.5. This preserves the arithmetic word and all angles. The net saving is one expected product, or 36 score points relative to the supplied Lane 1 compiler.

See NOTICE, LICENSE and LICENSES for provenance. Historical notices describe earlier revisions.
