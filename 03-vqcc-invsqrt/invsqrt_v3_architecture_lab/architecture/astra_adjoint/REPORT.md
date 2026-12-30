# Adjoint MAIN row · bounded negative result

## Result

For the key13 12-row MAIN interval, changing only the within-row checkpoint schedule does not remove its 0.25-product adaptive gap. The canonical L=7, C=3 schedule costs 10.5 before local CREDIT reductions. The existing measurement/sign-aware single-row Bellman recurrence gives 10.25. CREDIT is same-row: the scheduler checks whether a lower ghost carry is reproduced by a later carry placement within that adder. Key13's emitted row is also 10.25 after this same-row CREDIT. This is a scoped negative result. It does not show that a joint multi-row representation cannot improve.

The measured 12 rows together cost 123 in key13, or 10.25 each. With one added temporary they cost 114, or 9.5 each, but that is the Q37 control and worsens the complete score. The audit identifies this as the largest unaddressed arithmetic gap in the current pipeline. NORM and END cannot be added to this row-level saving without building and pricing a complete candidate.

## Method and evidence

check_bound.py imports the frozen key13 invsqrt_fc_narrow implementation and the existing Round 2 exact Bellman recurrence. It evaluates NW.plan(7,3), runs the emitted checkpoint moves through NW.run_moves, and independently solves the adaptive Bellman value. Assertions check the three values and write result.json.

Run from the shared scratch root with the provisioned research interpreter:

    & 'D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe' -B .\architecture\astra_adjoint\check_bound.py

The Bellman value reproduced here is 10.25. The report cited in ../diagnostic-invsqrt.md records that the earlier search included pay2, CREDIT, top-phase options and arbitrary adaptive ghost choices, and found zero gap for this (L=7,C=3) shape. That result uses the same fixed single-row carry graph and sign-repayment model. It does not cover changed carries, a wire representation spanning multiple rows, or cross-row phase transport.

## Actual adjacent-row support probe

`adjacent_support.py` runs the emitted key13 KMX over all 3,133,452 legal inputs with fixed zero readouts, then asks whether the carry measured at op 8956 (q32, b508) is an exact quadratic Boolean function of the 36 data qubits at the next q32 carry measurement, op 8995 (b509). The GF(2) solve includes the constant, all 36 linear terms and all 630 pairwise products. It returns **no solution** on the full reachable support. The zero-readout bookkeeping is checked as a positive control.

This rules out one concrete phase-transport move: paying b508's carry sign at that later cut using Z/CZ corrections over the data wires alone. It does not rule out using the intervening measurement record (including b508 or other HMR outcomes), a different cut, cubic correction, or changing the representation before this cut. The test is exact for the stated support and gate set, with readouts fixed to zero. A useful next test is to include the active classical measurement bits as variables and check whether an outcome-conditioned quadratic then exists without increasing the expected product cost.

## What remains open

The promising route needs to change the state crossing a row boundary. For example, emit a parity or partial carry in an affine frame that lets a later restoration reuse it, while preserving the original row's complete input/output relation and all outstanding HMR signs. A decisive test is a two-row emitter with an exact truth-table comparison on the row interface, followed by its full expected-cost walk including sign repayments and clean workspace. A local carry saving by itself is insufficient evidence of an InvSqrt improvement.

No candidate was emitted. No project files were modified.
