# R40 S3 · Sweeps that also restore their quadratic heads

<!-- SPDX-License-Identifier: Apache-2.0 -->

The implementation extends the Apache-2.0 #76 converter and uses its original field arithmetic, Syed Asad Ali’s decoder, the held-mask schedule and the Arena Neon polarized GF(16) tables. Preserve the reference distribution’s license and notices when integrating.

**PROJECTED saving of 977 unconditional Toffoli-like gates at Q ≤ 889 against #76.** The converter saves 225 on the way in and 752 on return. The scoped hook is in `sweep76.py` and `joint76.py`. It does not modify reference files.

**VERIFIED isolated.** The affected blocks cost 20,742 before and 19,765 after, counting each at its actual multiplicity. An independent walk through the installed #76 recursion gives the same difference with matched values, old-target masks and signs. This is a source-level result. No complete binary was emitted, no official or native verifier was run, and no score is claimed.

## What was duplicated

Let F = GF(4096), with modulus 0x1053, and let p = X² + X + d use the actual #76 converter place. During an upward step the unit u has two coefficients, its source C has m+1 coefficients, and its dirty tail has m entries. There are two assignments

    tail'[j] = p(t_j) tail[j] + u(t_j) C(t_j)
    head'    = u C mod p

The second assignment was a separate 99-T common-basis product and a destructive prefix. The first already evaluates the same degree ≤ m+1 polynomial P = u C at m points. Exactly two further evaluations suffice to recover P mod p. All point choices and linear maps are public.

At an R step the source is B, the unit is r, and m = n−1. At a Q or payload step the source is c, the unit is q, h0 or h1, and m = n−2. Source coordinates are those of the live chart. The first two words hold the remainder modulo p. The rows for the extra evaluations are taken through the inverse of that chart.

## Single sweep and prefix

For each of the m+2 interpolation columns w_j, use its reduction modulo p. Into the usual 24 clean prefix bits add w_j p(t_j) tail[j] before the old upward sweep, then w_j tail'[j] after it. The arbitrary old tail cancels. Two 42-T products, each fanned into both halves with an invertible linear output shear, finish the residue. Undo the input views, transport the new residue to the common K basis, swap with the old head, HMR the old head and adopt the original record. The upper bound is 865 occupied + 24 clean. Extra evaluations require no auxiliary word.

The forward Q sweep waits until its source-return prefix. The intervening direct cross uses c, q and the two payload rows, never the delayed e tail. Its full 24 scratch bits remain available. At R0 the two fused-cell operations read r, q_top, h and H. They finish before the delayed c sweep and still have all their scratch. No r input is consumed before its final use. The other R prefixes follow their sweep directly. On return the three plain rows are disjoint, with common read-only c.

## Joint return for m = 15, 13, 11, 9, 7

Using the original polarized formula separately for three heads would either repeat the source correction or require three clean words. The new schedule uses the decomposition

    u(t) C(t) = mixed(u(t), C(t)) + U(u0,u1,t) + G(C(t)).

It delays G until all three old heads have been measured. Each partial output receives the same G at a given point. The three old heads remain independent of G.

1. Put C in its first m+1 evaluations. Form the last evaluation by a reversible linear change of one coordinate. The extra point for m=15 is the projective point at infinity. Its inputs are u1 and the leading coefficient of C.
2. Process Q, H0, H1 in that order. Allocate 24 clean bits for the two missing evaluations. First map the pair of zero residue words and the scaled dirty tail into the complete evaluation basis. Accumulate all unit-only terms and all mixed terms there. Move the old head to the native basis, swap it with the extra evaluations, measure the old head, and free the same 24 bits. Its replacement can still lack G at this point.
3. Apply each common G correction once to all three rows, including the two extra evaluations. Invert the evaluation changes. This leaves genuine residue heads and the correct dirty tails. The caller enters the native chart and consumes the three existing prefix records in order. No intermediate sign or reciprocal service reads a partial result.
4. Keep every subsequent old-target, adjoint, inverse-norm and streamed quotient payment. This uses the all-prefixes-first order of `return_pass.install.restore`.

The 17th projective point needs no extra unit-only ANDs. The code solves the 276 pair columns for the existing 80 binary products and adds 24 linear columns. The checker verifies all 17 lifted formulas on every single and pair of the 36 input bits. There is no assumption that a unit, a source, an evaluation or a numerator is nonzero.

## Ledger against the merged reference

Here T counts three-quantum-wire operations in the #76 objective. All differences below are outside conditional branches.

| Scope | Sites | Before | After | Saved |
|---|---:|---:|---:|---:|
| Forward R at all eight nodes and Q except the leaf | 15 | 42m + 99 each | 42m + 84 each | 225 |
| Return R at all eight nodes | 8 | 42m + 99 each | 42m + 84 each | 120 |
| Return Q and both H at m=5,3 plus H only at m=1 | 8 | 42m + 99 each | 42m + 84 each | 120 |
| Return triple at m=15,13,11,9 | 4 | 95m + 240 + 297 each | 95(m+2) + 240 each | 428 |
| Return triple at m=7 | 1 | 882 + 297 | 1,095 | 84 |
| **Total** | **36 blocks, 46 prefixes** | **20,742** | **19,765** | **977** |

Independent tensor accounting removes 46 × 99 T. It adds 62 ordinary F products, removes the 21 plain F products at m=7, and adds 1,855 T of polarized work (eight additional shared points in the four existing triples, plus the nine-point triple). Thus 4,554 − 41 × 42 − 1,855 = 977. The #76 expanded census lists 2,931 separate mul12 and 523 separate mul24 after jets. With no other change, the new projection is 2,972 and 477 respectively, plus the added polarized terms. Reprice the changed counts if combining this with cheaper multiplication kernels.

The smaller single-prefix experiment in `sweep.json` and `walk.json` saves 570. **It overlaps the 977 and must not be added.** In particular its return Q at each long row and its three separate m=7 updates are superseded. No credit is taken for the forward Hermite jets, fused cell zero, 154-T centre product, unchanged downward xform3, chart changes, phase17, reciprocal rewrites, terminal border, or extraction caches. The leaf Q prefix has no paired e sweep and is left alone. All direct-cross products and their mask corrections remain present.

The selected #76 static count in `expected.json` is 325,796. **PROJECTED static count 324,819**, provided the unchanged jet and cache passes bind and the same surrounding lowering is retained. The isolated difference adds 166,144 CX and 2,324 SWAP operations. These are uncharged in the T metric. No binary-size, depth or native-runtime result is implied. Other simultaneous proposals touching these sites must be rebased on the replacement.

## Evidence and limits

- `ledger.json` reconciles all 36 bindings with the tested layouts and the reference census. It pins the source and test digests and separates the isolated result from the full-circuit projection.
- `columns.json` compares the actual old and new CNOT, SWAP, CCX and HMR actions for each of the 21 distinct layouts. It checks 312,894 bit-sliced inputs comprising a zero row per layout, all 865 single-bit inputs per layout and all 294,708 pairs of possible nonlinear controls. The harness asserts that every CCX control is linear in the original head and source bits and cannot depend on a tail, spectator or prior product. Thus no higher-degree or omitted mixed columns are possible for these blocks. The old and new measured words match bit for bit on all 744 HMR outputs across the layouts, so their phase functions agree for arbitrary measurement masks. Each block ends at 865 live qubits with all work clean.
- `joint.json` covers all 11,322 nonconstant degree-one and degree-two columns of the 17 lifted formulas and 256 seeded arbitrary words per joint layout. Zero-source, zero-unit and dirty-tail cases are included. Omitting the entire old-head sign correction gives 616 sign mismatches across 1,280 samples. All repaid cases match.
- `sweep.json` checks the ordinary interpolation identity on 408 field coefficient pairs, the actual 42- and 99-term tensors on 144 and 576 binary basis pairs and 20 layouts with 256 lanes apiece. It includes the earlier limited schedule. Old-mask tests use saved test inputs for repayment, including off-domain zero sources. A nonzero source is divided back independently.
- `walk_joint.json` pairs the actual #76 fwalk dispatch with the installed hook. It executes the original direct-cross pencil, centre products, upward and downward maps, adjoint consumption, half scales, handoff order and outer mask consumers. The 64 seeded lanes include zero payloads and dirty spectators. Initial and returned states agree, all 5,700 modeled HMR bits match, and there are zero sign errors. The test substitutes value and phase oracles for unchanged reciprocal services, the leaf scalar operation and the unchanged inverse of fused cell zero. It checks the forward boundary before that inverse and the restored boundary after the return. The two subset charges in this file exclude those services and are not whole-stage totals.
- A zero residue times an arbitrary head has identical forward value and HMR semantics in both implementations. Such a multiplication is not invertible on arbitrary data at zero. This change inherits the original singular-pivot and exceptional-input limitations. No new inverse or nonzero promise is introduced.

## Chair integration

Put this directory on the compiler Python import path. Immediately after `install_converter_hooks(f)` inside `polarized_gf16_kernels.install`, use the following in a separate candidate tree.

~~~python
import sys, sweep76
sweep76.install(f, sys.modules[__name__], grouped=True)
~~~

The hook redirects only the two sweep emitters and the prefix dispatcher during the top-level fwalk, then restores all three in a finally block. It asserts the site counts, operand identities, native delta, ungated masks and entry width. It assumes the existing single-threaded emitter. The surrounding check for the original source hash and fixed census would need a separate candidate manifest. Retain the #76 checks for eight jet bindings and both extraction cache intervals. The old polarized counter sees only the still-original downward groups. Use the hook audit or a fresh gate trace for the new joint returns.

## Reproduction

From the assigned tandem root with the requested CPU and TEMP environment, run each script separately through the guard.

~~~powershell
python -I -B guard.py s3/test_columns.py
python -I -B guard.py s3/test_joint.py
python -I -B guard.py s3/test_joined_walk.py
python -I -B guard.py s3/test_sweep.py
python -I -B guard.py s3/test_walk.py
python -I -B guard.py s3/ledger.py
~~~

The sweep and plain walk tests also reproduce the smaller overlapping experiment. The final script reconciles the receipts. The tests read the #76 arithmetic sources in place and use a local bit-sliced builder. The maximum peak RSS reported for the selected tests was 40,595,456 bytes. No external simulator, emitted circuit or verifier is required.
