# DQI phase oracle for RS(4095, 4025)

Syed Asad Ali built the original v12 decoder. The two builds here use the v12 source archive from James Barlow's Quantum Voodoo and the quadratic, projective m4 compiler by Matt Liston and contributors. See NOTICE and notices/ for attribution. The changes here are Apache-2.0. Upstream credits the initial GF(8) table behind its rank-62 witness to a CC BY 4.0 paper. That attribution is retained.

## Circuit contract

The input has 70 twelve-qubit syndrome words and 4,095 twelve-bit classical masks. The decoded error magnitudes are used only through their masked phase. The measured wires must be returned to zero, the quantum syndromes must be restored, and phase corrections for all measurement outcomes must be paid.

The build excludes the two JA and JB tables recovered from a compiled v13 decoder. The earliest projective steps instead use the v12 field routines. For an A step the two operations cost 84 and 99 Toffolis. For B they cost 99 each. Later steps combine the two outputs in an aligned Wronskian chart at 166 Toffolis. The external source bundle contains no circuit or prebuilt extension. Compiler setup separately checks the original competition host library and verifier hashes.

The schedule uses a 24-bit reciprocal carry and the in-place projective recursion. In a simple step the numerator and denominator become ((d + P(α)n)/κ, n), with public nonzero κ. In the repeated-node construction the second word also accumulates a derivative term. Old registers are measured, and the return traversal pays the corresponding phases when the values reappear. The polynomial synthesis updates (N,D) to (D, qᵢN + PᵢD). The fused converter computes the scan numerator using the two degree-17 payloads. The classical mask projection removes 69 fixed positions. Each remaining position uses ten temporary ANDs and one final phase gate. The source contains 4,026 cells costing 44,286 static Toffoli-like gates. The active count depends on the selected mask. Replacing this with an ungauged 4,095-point zero-Forney scan at 45,045 would add 759 static gates.

## Coupled border update

The converter has two length-17 additions with the same coefficient vector A. Their targets are U and S. The multipliers are H and Q. In both directions, for each index j, XOR AⱼH into Uⱼ and AⱼQ into Sⱼ.

The new implementation in coupled.py constructs fresh CRT maps over GF(4) from the official Kickmix field. A degree-five polynomial represents one field element. Its product has degree at most ten. Four finite linear evaluations, the leading coefficient and three irreducible quadratic residues determine the eleven product coefficients. The quadratics are z² + z + ω, z² + z + ω², z² + ωz + 1, with ω² = ω + 1. Three Karatsuba products per quadratic give 14 scalar sites.

At one site, write x = u + ωv for the varying coefficient and y = r + ωs for either of the two shared scalars. The two product bits are

    low  = (u XOR s)(v XOR r) XOR uv XOR rs
    high = (u XOR r XOR s)(v XOR s) XOR uv XOR rs XOR s

The uv term is common to both multipliers. Each rs correction is common to all 17 coefficients. Exposing binary parities in place and fanning each product out by conjugation costs five ANDs per coefficient and two per site for shared corrections. This gives 14 × (5 × 17 + 2) = 1,218 Toffolis versus 2 × 17 × 42 = 1,428. The difference is 210 per direction. The kernel uses zero ancillas. The GF(4) identities are tested on all 16 pairs, the lifted map on all 144 binary basis pairs and the gate sequence with 4,096 dirty-target round trips through the competition library. This construction follows the shared-correction idea in Tony Li's D16 and Jake Damico's pair70 analysis. No recovered table is loaded.

In the second variant the aligned chart starts at node 6. Four post-hoist double steps each save (183 + 198) − 2 × 166 = 49 gates. The installed rank-one endpoint hook prices both chart endpoints at 84, a total of 168. The net saving before common post-passes is 28 per direction. Node 5 would have only three double steps. The first estimate counted the entering endpoint as an ordinary 99-gate product. The emitted stage counts confirm the lower cost of 84.

## Resource accounting

The Google compiler provides the GF(2¹²) Toom-4 tensor. The field polynomial from Kickmix is 0x1053. costs.py checks the full Cirq builder on 4,096 nonzero-or-zero accumulators using its native bit-sliced simulator and validates all 144 basis products. The lightweight compiler invokes the same arithmetic helpers without importing the entire Cirq environment. Identical 42-term tensors are checked when the control has already been run.

The packed delta-log BM control has 2,965 qubits and 1,010,254 CCX. Its complete decoder with ancilla reuse has 3,805 qubits and respective key-equation and Chien/Forney charges of 1,860,060 and 957,946. That circuit exports quantum locations and magnitudes. Its interface is different from the required masked phase. Google's line-pebble DP charges each checkpoint one optimistic product. With 840 pinned qubits, 24-bit checkpoints and Q ≤ 940, four pebbles fit. Even the 16-step control has no feasible clean Bennett plan under that cap. This does not exclude other algorithms.

The native allocator counts live qubits at emission. INFO_TAG boundaries make the static stage counts auditable after rewriting. post.py uses the m4 retention, AND merge and rank merge planners, then applies their edits with qhdl to the original binary stream. Classical-only operations are omitted from the planners' views. Conditions, all quantum touches and the original operation order remain present. The plans never replace a classical-only instruction. A small fixture tests index mapping across interleaved operations. The independent qhdl liveness analysis uses register gaps and reset-separated intervals. The Google allocator cross-checks the stage envelope. These are schedule-specific quantities.

The retention sweep varies the spare budget from the emitted width through 940. It counts the static cost before merge passes. Widths below the current schedule remain unmeasured unless a validated recolouring reaches them. The sweep cannot prove a global optimum across all decoders. gate_limits.csv separately gives exact strict integer limits from Q = 885 through 940 at fixed failure counts. Only the official verifier gives a score for a full artifact.

### Conditional minimum over the planned widths

There are 52 feasible retention plans per build. Let U count unconditional gates before retention, s(q) count the savings from the native plan at width q, and C be any common nonnegative mean charge from guarded gates. Hold the four additional merge savings fixed. Then

    T(q) = U − s(q) − 4 + C
    (q+1)² T(q+1) − q² T(q) = (2q+1) T(q) − (q+1)² [s(q+1) − s(q)].

The right side is strictly increasing with C. At C = 0 it is positive for every adjacent pair on both curves. The largest marginal saving is only 92 T. The calculation in expected.py records all 51 integer differences per member in receipts/{hybrid,early}/width-proof.json. Multiplication by any common positive R preserves the ordering, as does averaging over the same workloads. The minimum for that model is therefore Q = 889. This proof assumes the same conditional work and failure counts for each workload. A new compilation may change the sampler seed, the conditional charges, the admissible merges or the error behavior. The proof makes no assertion about independent salt outcomes, new schedules or unrelated decoders.

## Validation

The Rust package is the checksum-pinned Linux x86-64 wheel of kickmix-engine 0.6.0. The optional qhdl workbench and public dataset are unnecessary because all inputs are local generated files with explicit stage tags. The mathematical controls, compiler traces, Rust prescreens and unmodified official runs have separate receipts. validate.py imports the competition's unmodified verifier and calls its verify function with the standard spec and no seed override. The three predeclared salts are the empty string, hybrid-proof-A and hybrid-proof-B. A short prescreen has a different statistical penalty and is never reported as a competition score. All results are local. No submission is made.

The two diagnostics use common inputs. In compare.py the upstream dqi_fast_rank program first prices the hybrid circuit over one 400-batch draw using its own fixed anchor, then uses 32 of those batches for paired state comparison. It reports agreement of phase, output registers and the per-shot verdict. The 8,192 checked shots cannot establish equality on the remaining inputs. The separate cross_draw.py experiment fixes the sample seed to the one generated by the early circuit's default salt. It checks the Rust replay of that circuit against its official receipt, then replays the same inputs and measurement seeds on hybrid. This experiment reports error locations and gate counts only. Neither diagnostic is used to select a seed or change the official score.

For each KMB, the pipeline retains the raw source-generated circuit, the in-tree edit scripts and a ledger for the resulting circuit. The temporary text views used by the planners can be discarded after the sweeps. Native Windows can run the NumPy-based planning steps. The supplied rebuild script runs the full pipeline on Linux x86-64, where the official Kickmix library is loadable. Use a fresh extraction. The script does not read other competition entries, and all runtime outputs are located beneath the generator directory.
