<!-- SPDX-License-Identifier: Apache-2.0 -->
# R40 S1 · Combining the return masks before the norm reduction

**Keep #76. The accepted saving at Q ≤ 889 is 0 T.** I tested one replacement of the quotient payment at 16 S1 return sites. The version using clean qubits costs 158 T per payment but needs 45 extra qubits. The version that fits uses 24 extra qubits and one borrowed 12-bit word. It costs 335 T. A rank calculation also limits what reordering and repeating these particular products can save.

## Ledger

**VERIFIED isolated** refers to local formulas, gate counts and tests. **PROJECTED** refers to substitution at #76 source sites before lowering. T counts CCX, CCZ or equivalent nonlinear quantum operations. A CZ with a known mask and a matched AND erasure have zero T cost. No complete decoder, competition verifier or binary circuit was run or generated.

| Payment and any required exit | Sites | #76 static T per site | Clean version | Borrowed version | Live qubits at entry |
|---|---:|---:|---:|---:|---:|
| Short pivots 1–2, two targets | 2 | 218 | 158 | 335 | 864 |
| Nodes 3–6, four targets | 4 | 218 | 158 | 335 | 864 |
| Nodes 7–8, four targets | 2 | 293 | 242 | 419 | 864 |
| Nodes 9–15, four targets | 7 | 294 | 242 | 419 | 865 |
| Node 16, two targets and scalar mask | 1 | 294 | 242 | 419 | 865 |
| **PROJECTED total** | **16** | **4,246** | **3,368** | **6,200** | |

* The clean schedule projects to **878 fewer static T** at Q = 910. Its peak is 909 before node 9 and 910 thereafter.
* The borrowed schedule projects to **1,954 additional static T** at Q = 889. Its peak is 888 or 889.
* The #76 final child correction skips 19 T if the six fresh child masks are all zero. With fair independent masks the reference expectation for these sites is 4,241.25. The two projected changes are respectively 873.25 saved and 1,958.75 added. These figures omit any downstream compiler effects.
* The chart exit must be restored separately at 10 sites, costing 840 T altogether. Adding the missing 84 T per exit is essential. The original source already includes the exit in the 293 or 294. Its 82 T advantage over separate exits is already paid.

The site counts come from [sites.py](../../source76/sites.py), [carry_flip.py](../../source76/stack/fixed_input/runs/20261119T020200Z-return-payments/carry_flip.py), [confluent_ext.py](../../source76/stack/code/confluent_ext.py), [r2_early.py](../../source76/r2_early.py) and [return_pass.py](../../source76/return_pass.py). The stream cost is 45 + 15 + 19 + 3(15 + 25) + 15 + 4. In [s1_dual.py](../../source76/s1_dual.py) the exit path costs 42 + (63 or 64) + 70 + 99 + 15 + 4. The retained child and the transformed 13-helper inverse are included. The 99 in that sum already combines the norm rebuild and the exit.

The forward flip, its nine fused chart/norm calls, the final 154-term conjugate/exit operation, return value multiplications, flag handling and seven #76 norm handoffs remain unchanged. The [expanded census](../../meta_flip_37/results/expanded_census.json) lists 360 aligned updates, 20 standalone endpoints, 20 JB calls and four short calls. No saving is attributed to these. In particular the 20 standalone entry operations cannot fund the ten newly separated exits. No other stage receives credit. [ledger.json](ledger.json) contains the per-site projection.

## The fused payment

Work over F = GF(4096) modulo 0x1053, with K = F[θ] and θ² = θ + 2048. Write u = a + bθ and D = N(u) = a² + ab + 2048 b². The reciprocal is inv0 with inv0(0) = 0. Convert a classical bit mask m to its unique trace-dual coefficient μ by inverting the binary Gram matrix of the absolute trace pairing. Then m·x = Tr(μx).

On the reciprocal-carry return, u has already been restored. The new product masks mᵢ refer to the inputs tᵢ/u of the reverse multiplications. The source mask m refers to inv0(u). The last nonflip node has an inverse-norm mask instead. Combine the two types as

    W = μ + sum_i μᵢ tᵢ = c + dθ
    Y = a d + b c + σ
    sign exponent = Tr_F(Y inv0(D)).

Here σ is the F trace-dual of the scalar mask. This follows by taking the high coefficient of W times conjugate(u). At u = 0 the exponent is zero, including for nonzero σ. This validates the phase function on zero. The surrounding consuming multiplications require an invertible pivot to recover arbitrary old targets. Neither this identity nor the tests extend #76's domain at a singular pivot.

The joint product is

    (a + ε c)(b + ε d) = ab + ε(a d + b c),  ε² = 0.

Use the 99 rank-one terms of the #76 dual-number tensor with a new role for its high output. For every term both low input masks are nonzero. Put the two low parities on different u halves, add the required high parities of W using classically conditioned CX/X, operate on the output fanout with one CCX and undo the two pivots. W is never allocated. The coefficients in W depend only on classical masks. This remains valid when all target masks vanish. Add the linear Frobenius columns and scalar offset afterward. [trace_pair.py](trace_pair.py) models those conditioned linear maps by bit-sliced XOR. It does not emit a native controller or price its classical operation count.

**VERIFIED isolated, clean schedule.** Allocate 12 + 12 clean qubits for D,Y. Use 99 T for the joint block and call the pinned quotient_phase62.phase_inverse_trace_twelve with the #76 phase17_component binding. The nested dual product consumes 42 T and 12 qubits. Its GF64 phase consumes 17 T and nine more. HMR the nested words and pay the bilinear and linear masks with their still-live controls. HMR D,Y and pay against the same 99 outer forms, Frobenius columns and the classical σ offset. Total 99 + 42 + 17 = 158 T with 24 + 12 + 9 = 45 helpers.

**VERIFIED isolated, borrowed schedule.** Keep D clean and borrow a disjoint 12-bit spectator R, with arbitrary initial state. The same 99 terms produce D and R + Y. Pay Tr_F((R + Y)/D) with the #76 phase6 kernel using its 12 helpers. Restore R by XORing the two 42-term products ad,bc and the scalar offset. One clean parity pivot fits here. Pay Tr_F(R/D) through the same phase6 and erase D by HMR against u. Both terms use inv0. The R-dependent signs cancel even for a coherent spectator. No HMR is applied to R. Total 99 + 76 + 84 + 76 = 335 T. Only after the measured phase has been settled may an aligned caller change the old e by the 84-term endpoint.

## Why reordering these products misses the target

**VERIFIED isolated, restricted model.** [cut.py](cut.py) and [cut.json](cut.json) give an independently replayable rank certificate. It applies to the actual 99 outer and 42 inner products with the specified linear maps, all incoming independent quantum words preserved, and both inner outputs materialized before the GF64 leaf. Products may be interleaved or recomputed. Between products only linear changes of basis and erasures of unneeded rows are permitted. Every recomputation uses a term of the same original list. Fix any nonzero target mask so u and W can range independently. Constants and linear shifts do not change the required homogeneous outer coefficients. This argument makes no claim about changed nonlinear gates, a different tower, implicit outputs, a promise on reachable data, or using a separate phase circuit instead of this value path.

1. Let x be the 24-bit pair D,Y in the GF64 tower, ordered as left and right 12-bit inputs. For the 42 inner products write their two input forms as ℓᵢ and rᵢ and their 12-bit output column as vᵢ. Here ℓᵢ = rᵢ on the respective halves. The 99 outer binary product matrices are independent. The 42 inner functions are independent modulo degree at most two in the original u,W. The latter follows from rank 42 of 80 explicit third differences, which annihilate every quadratic. Full rank of the displayed rows is an exact witness despite the seeded choice of directions.
2. Consider the instant just before the first gate whose removal from the remaining inner list makes its input forms lose rank. With repeats, use the last occurrence of each term. At this instant all 24 independent x directions are still needed. After the gate some nonzero 12-bit direction h disappears. Every term with ℓᵢ·h = 1 except the gate in question has already had its last use. For all 4,095 possible h and all 86,016 choices of the last affected gate, the finished columns span at least 11 output directions. These 11 independent nonlinear partial sums must survive for the inner output. They cannot be recreated from remaining products by linear changes.
3. Pull those finished controls through the actual tower basis. In every case their required outer supports cover all 99 terms. Thus all 99 have been computed by this instant. Without further computation the 24 input directions and 11 partial outputs require **at least 35 helpers**. The resulting lower bounds are Q = 899 or 900. This bound does not say the straightforward 45-helper peak is minimal.
4. For a schedule that repeats outer terms, restrict the 24 required directions to the columns of the outer terms that will never be regenerated. Their rank must still fit beside the 11 partial outputs. The 99 columns partition into four disjoint bases of 24 and three remaining columns. With 25 helpers, at most 14 columns per basis can survive without recomputation. With 24, at most 13 can. This forces at least 40 or 44 extra T respectively. Even allowing free cleanup, the **PROJECTED** upper limit with the same leaf cost and exit accounting is 878 − 8×40 − 8×44 = **206 static T**.
5. The literal phase17 leaf simultaneously holds 12 inner outputs and nine raw signals. Their third-difference rank is 21. If the original post-leaf HMR correction is kept, it again requires the full 24 input directions of the inner tensor after that peak. Only four or three other rows fit. The same four bases force at least 80 or 84 repeated outer terms. This stronger bound replaces the previous one. It gives **PROJECTED at least 434 additional static T** for all 16 sites, with no profitable subset under this cleanup. The direct straight-line phase_product correction has all the input forms. A different repayment that avoids these forms falls outside this last bound.

A useful follow-up would have to bypass the materialized inner value pair or change the nonlinear factorization. Merely moving the same 42 products earlier cannot reach 500 T. For a uniform service with separate exits the static budget is at most 181 T per payment to clear 500 T saved. This leaves 23 T above the wide formula.

## Tests and scope

* [tests.json](tests.json) records **8,192** isolated schedule executions on paired inputs, including zero, subfield elements, nonzero high words, zero masks, basis masks, scalar-only and combined cases. All phases and source, mask and scratch checks passed. Omitting one outer HMR payment caused 64 errors in 512 lanes. Omitting the dirty-word compensation caused 257 in 512. The 576 dual basis pairs and 720 trace-dual pairings were also checked.
* [seams.json](seams.json) and [last_node.json](last_node.json) record **2,560** additional paired schedule executions at nodes 3, 7, 9, 15 and 16. The #76 public order was regenerated as 0,1,2,10,15,11,14,12,13,9,5,3,8,4,16,7,6. The four-target tests ran the deferred inverse and reciprocal carry forward and reverse, including the two next-word products, checked intermediate quotient values, then restored all words and phases. Node 16 ran the fused conjugate/endpoint, two direct divisions and the scalar-mask return. All passed. These are isolated arithmetic boundaries with a spectator in place of the live flag, not entire extraction walks. The two early pivots use the tested two-target constant-mask interface. Their full special recurrences were not replayed.
* [isolated.py](isolated.py) loads selected plain arithmetic functions in memory from the local pinned Apache-2.0 source, uses polynomial fields and an independent bit-sliced gate model, and checks every released quantum wire. Matched AND cleanup is modeled as its exact primitive with a control check. Explicit HMR uses seeded masks and the corresponding sign. Reference formula hashes are in the result files. Arithmetic credits and the original license are retained in [NOTICE](../../source76/NOTICE) and [LICENSE](../../source76/LICENSE). No reference file was changed.
* The local tests sample measurement outcomes. No score, universal reachability claim or end-to-end equivalence is inferred. The guarded tests used one CPU, no GPU, and measured below 52 MB peak RSS per process on this run.

## Replay

From tandem_39_40 with the guard environment in the request, run these short jobs separately. The guard changes the current directory to s1.

~~~powershell
$env:CUDA_VISIBLE_DEVICES=''
$env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'
$env:TEMP=$env:TMP=Join-Path $PWD 's1'
python -I -B guard.py s1/run.py
python -I -B guard.py s1/seams.py
python -I -B guard.py s1/last_node.py
python -I -B guard.py s1/cut.py
python -I -B guard.py s1/ledger.py
~~~

