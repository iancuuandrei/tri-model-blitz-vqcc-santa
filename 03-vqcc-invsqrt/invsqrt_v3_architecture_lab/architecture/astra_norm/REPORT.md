# Astra Max · joint normalization and scale

## Corrected cut and result

The relevant key13 NORM boundary is KMX operation 437, which is circuit operation 414 after excluding the 23 register declarations. An earlier probe used the wrong later cut and its result is superseded.

At the correct boundary, the 36 wire truth tables plus the constant have affine rank 27 over all 3,133,452 legal x values. The dispatch predicate g = [x <= 15] is not in this affine span. It is, however, exactly the degree-2 polynomial

`g = q0*q29 XOR q22*q29 = q29 & (q0 XOR q22)`.

The two monomials share q29, so one CNOT basis change followed by a single CCX computes g.

The polynomial was found by Gaussian elimination over the exact bitset support, not inferred from a sample. q29 is 1 on all x=1..15, q22 is 1 on 12 of these 15 inputs, and q0 is the remaining differentiating bit. The script confirms equality to the target on every legal x.

The predicate is present as a one-product nonlinear function of available wires. Its lifetime collides with existing use of all scratch positions before q0's first update. In the baseline, q0 is untouched until KMX operation 1232, but the polynomial identity stops matching when q0 changes. q22 first changes at 2590 and q29 first enters a Toffoli at 2591. Every scratch wire q22 through q35 is used before operation 1232. In particular q35 first participates in a CCX at operation 1051, during the ROOT/CENTRE portion. Retaining g on an otherwise clean wire therefore conflicts with that schedule or needs an allocator permutation / alternate temporary. ROOT peaks at 35 live qubits and CENTRE reaches 36. No full candidate was emitted, so no complete-circuit score improvement is claimed.

## Experiment

`experiment.py` hash-checks key13, simulates its KMX through operation 437 on all legal inputs using the existing QHDL bit-sliced simulator, computes the affine span, and separately checks the span of all degree-one and degree-two monomials in the 36 live wire values.

Run from the shared scratch root:

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
& 'D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe' -B architecture\astra_norm\experiment.py
```

The captured full-domain result is in `result.json`.

## Next decisive test

Use one clean position at the NORM boundary to store g with a basis-change CNOT and one CCX, then perform a liveness-aware search through ROOT, CENTRE, and DIV1 for an allocation that avoids the operation-1051 use of q35 and the CENTRE peak at Q36. Check that the retained wire can survive to the q0 consumer at operation 1232. If a borrowed position cannot be found, test recomputation at operation 1232 from the then-live operands. Measure the complete forward/reverse costs and sign repairs before making any claim that the one-product predicate is profitable. The 11.125 product NORM comparison is a gap to a separate public circuit, not available profit in this circuit.

The experiment is an exact truth-table result for this fixed interface. I did not implement predicate retention through ROOT, CENTRE, or DIV1, so downstream encoding and full-circuit costs remain unknown.
