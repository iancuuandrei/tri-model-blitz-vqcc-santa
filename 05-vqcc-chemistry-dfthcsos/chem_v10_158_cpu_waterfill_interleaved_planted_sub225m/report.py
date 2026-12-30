# SPDX-License-Identifier: Apache-2.0
from summary import *
r=read('results.json');wa=read('waterfill_analysis.json');data=read('chem_strike_v158.json')
cs=data['summary'];cases=data['cases']
walk=read('projected_walk.json')['rows']
table=read('price_table_waterfill_v158.json')
s=table['summary'];prices=table['prices']
def pair(m):return '%.4f / %.4f'%(m['error_1']*1000,m['error_2']*1000)
def score(k):return walk[k]['projections']
def shape(k):return k.replace('_','/')
def met(k):return cases[k]['raw']['metrics']
def best(row):return pair(row['metrics'])
lines=[]
def add(line=''):lines.append(line)
add("""<!-- SPDX-License-Identifier: Apache-2.0 -->
# V10-TITAN 158 · Water filling and the cost of freezing a lane

**KILL for this direct recipe.** The most favorable fixed-model relaxation still rules out a 1.3× improvement over Schur-ordered P11 on each original tree. The largest P7/P9/P11 gain in any of the four reported model comparisons against the measured #156 order is 1.522×. It includes reordering and falls short of 1.8×. No new table passed raw chemistry. No A100 job or best.zip was triggered. There is no verified competition score below 230M or improvement over #148.

**Resource exception.** Three aborted chemistry processes peaked at 248,000,512 bytes. A nested import of guard131 had replaced the requested 210 MB or 145 MB Windows limit with 248 MB. The first compiler processes were also exposed to this reset but stayed below 133 MB. Their limits were reset in place. The local adapter now aliases the dependency before import and checks the effective hard maximum with GetProcessWorkingSetSizeEx. All affected chemistry fits were discarded and rerun. Every saved circuit was replayed again in a separate process with the corrected guard. The original failures remain in logs/peak.jsonl. This run cannot claim all-attempt compliance.""")
add(f"\nPeak RSS for retained work was **{r['retained_peak_rss_bytes']:,} bytes** per process. Workers used CPU only, one numerical thread each, no torch, no GPU access, no remote sync or submission. All outputs are local.\n")
add(f"**VERIFIED separately.** All three original bases passed. All {cs['raw_cases']} new raw evaluations failed. Best new minimax e1 / e2 was **{best(cs['best'])} mHa** ({cs['best']['case']}). Best multi-batch was **{best(cs['best_multi'])} mHa** ({cs['best_multi']['case']}). The 192 follower and 26 support circuits use deterministic test endpoints.\n")
add("""## Schur model and a schedule-independent lower bound

The original 7-bit tables and the six #156 diagonal files are read-only inputs. The three continuous sources are #156's local relaxations of the winners. These are H2 fits. They carry no fresh independent H1 pass. For each group write K = (UUᵀ)² elementwise, g² = diag(W(WᵀKW)Wᵀ), and zⱼ = 2(uᵢ·uⱼ)(vᵢ·uⱼ) for edge tangent vᵢ. The zero-ridge weight-eliminated diagonal is

    hᵢ = 2 g²ᵢ [2 (‖vᵢ‖² ‖uᵢ‖² + (uᵢ·vᵢ)²) − zᵀ K⁻¹ z].
    Bfixed = 10⁶ (π/64)² Σ hᵢ 4^pᵢ / 12. B7 uses p = 0 everywhere.

Recomputing the full diagonal from forward tangents on two reordered charts per input gives max |Δh| below 1.63e−14. Every baseline matches #156 within 1e−10 in ratio. The hybrid measure gives p=0 edges their Bennett term. For p>0 it uses the minimum weighted squared tick error over the 64 legal signed ticks grouped by residue, preserving the original bank indexing including the 76 H1 addresses. Independent minima choose H separately per endpoint. Shared minima sum all same-lane costs before choosing a common lift. The two-body metric assigns zero weight to H1. Actual finite-data sums are also recorded. The fixed, hybrid and pure finite-data quantities describe different noise assumptions. None is a final FCIDUMP error.

For each edge let s be its sum of h normalized by the total. Ignoring topology and per-batch quotas, the lightest 5P edges can absorb the entire suffix budget by the rearrangement inequality. The j-th bit on one edge adds 3s·4^j for j from 0 to 5. All increments on that edge are ordered, so taking the cheapest required increments globally solves the relaxed integer problem exactly. This gives a **lower bound** on every legal fixed-model cost on the same tree. A p=6 lane multiplies its term by 4,096. Even the softest leaves are too stiff to justify this.

Relaxed P11, independent fixed B/B7. The extreme profile uses 00055, 00266 and 00466 in successive tiers. The best listed profile is the minimum over the three prescribed profile ladders and evaluated orderings. The integer DP column optimizes each evaluated ordering. The last column gives the maximum gain over #156 Schur ordering allowed even without topology or per-batch constraints.

| Shape | #156 measured | Schur order | Extreme | Best listed | Integer DP | Optimistic floor | Gain ceiling |
|---|---:|---:|---:|---:|---:|---:|---:|""")
for n in NAMES:
    z=wa[n+'_continuous']['layouts']['P11']['fixed_I']
    add('| '+shape(n)+' | '+' | '.join(f'{v:.5f}' for v in [z['reference'],z['schur'],z['extreme']['ratio'],z['profiles']['ratio'],z['best']['ratio'],z['bound']['relaxed_dp']])+f" | {z['bound']['gain_ceiling_schur']:.4f}× |")
add("""
**Best ratios by objective** on the original trees. Each cell gives independent fixed / shared fixed / optimized independent hybrid / optimized shared hybrid. Different entries can use different orders and width vectors. Full witnesses, measured controls, profiles, and DP results reside in runs/*.json, indexed with hashes in waterfill_analysis.json.

| Input | B7 (mHa²) | P7 | P9 | P11 |
|---|---:|---|---|---|""")
for n in NAMES:
    for label in ('7bit','continuous'):
        d=wa[n+'_'+label]
        add('| '+shape(n)+' '+label+f" | {d['B7']:.2f} | "+' | '.join(' / '.join("%.3f"%d['layouts'][t][k]['best']['ratio'] for k in ('fixed_I','fixed_S','hybrid_I','hybrid_S')) for t in ('P7','P9','P11'))+' |')
add("""
### Topology, alternative tree and integer DP

The parent of a split is the last split that touched its incoming wire. Tracking both outgoing wires preserves all dependencies. The scheduler tries reverse leaf removal and Schur prefix packing followed by strictly improving legal transpositions. The mild variant reserves five soft legal terminal positions. All parent margins are positive. Before the carrier gauge, every permutation reproduced the vector bit for bit in FP64. After gauge alignment the maximum component difference was 8.89e−16 or less. The entrywise projector bound was below 1.78e−15. This is 0.000000 mHa at the requested precision. The permutation search is heuristic.

A terminal split consumes two final output wires, giving a sharp upper bound of 38. Pairing orbitals in mass order and combining pairs by a Huffman tree reaches that bound. The new chart is exact before rounding. Its finite 7-bit requantization penalty is large, even before planting. The table compares relaxed inputs.

| Shape | Original terminal splits | New terminal splits in B4–B14 | New best fixed P11 | Requantization proxy (mHa²) |
|---|---:|---:|---:|---:|""")
for n in NAMES:
    orig=wa[n+'_continuous'];d=wa[n+'_continuous_maxleaf']
    add(f"| {shape(n)} | {orig['orders']['schur']['total_leaf_splits']} | {d['orders']['schur']['tail_leaf_splits']} | {d['layouts']['P11']['fixed_I']['best']['ratio']:.4f} | {d['actual7']:.2f} |")
add("""
For a fixed order the DP starts at cost zero and zero used bits. At each lane it tries every feasible exponent, adds the exact lane cost, and retains the minimum for each new sum. For the shared #156 ladder the state is a vector of used bits, one per distinct tier. A lane action is a nondecreasing exponent history. Counts are identical inside a tier, so monotonicity forces the same widths throughout that tier. A common residue lift has already been minimized in each action. This proves optimality within the specified layout and contract. The independent model also records unconstrained per-batch minima. For actual independent transitions the compatible DP adds the same endpoint lookahead as in shared mode while keeping H independent. In this way the target mixed rank is available at tier boundaries.

### What the rank identity actually says

For two endpoints with the same carrier, each lane has six interior directions. If both endpoints plant the same p, at most 6−p survive the mixed high/low projection. The sum m is the generic attainable rank. Universal equality is false. Taking identical endpoints gives zero. Taking zero residues at both endpoints keeps mixed rank 16 in the witness but produces only five independent high controls modulo constants and the seven address bits.

For differing widths only the intersection of the prefixes cancels in the mixed projection. Shared H contributes 5 + Σ min(p_prev,p_next) invariant high controls when the corresponding bank vectors are linearly independent. Shared residues alone do not require monotonicity. The #156 one-step lookahead **does** need componentwise nesting to obtain every intended incoming rank at the stated endpoint budgets. A general schedule can instead hold the union of both incident requirements. For the tested m20 to m16 change without lookahead, the result was m20 and 15 high controls. Crossing 00266 and 01166 gave m17 and 18 controls despite both having a nominal m16 budget.

All eleven requested profiles passed generic rank tests at all four L values and both contracts. The signed grid had to be corrected for p=6. For H in 0..31 its only valid tick is H, otherwise it is H−64. The old constant bounds gave H−64 for every H. Exhaustive signed-tick checks and a second bounded floor/ceil implementation agree. See crosschecks.json and waterfill_analysis.json.

## VERIFIED circuit prices

The four emitted width vectors are 00055, 00266, 00466 and 00666. For each address count and m a strict initializer starts an eight-transition chain. Each L15/L14/L13/L12 series runs with shared and then independent H. The omitted ANF masks are empty, {15}, {14,15} and {9,11,13}. The generator solves each missing coefficient at the corresponding occupied pivot. This preserves the carrier and planted bits. Partial banks have no fabricated rows.
""")
add(f"Unmodified recover_words_from_circuits checked {s['verified']} circuits at 64 shots per address per direction, with {s['address_shots_per_direction']:,} address shots each way across the loaders. The initial check used four seeds of 16 shots. A second check read each saved KMB and used one fresh batch of 64 shots. Peak circuit width {s['peak_qubits']}, zero errors in all four channels, zero Z_POW, {s['rejections']:,} rejected symbolic mutations ({s['min_mutations']} per circuit). The checks cover concrete endpoints.\n")
add("""In each cell the prices are ordered by L15 / L14 / L13 / L12. S and I stand for shared and independent. All #156 shared L15 m20/m16/m14 and L12 m16 reference prices are reproduced at A=1408 and A=1473.

| A | Contract | m20 | m16 | m14 | m12 |
|---:|---|---|---|---|---|""")
for A in sorted(prices):
    for contract in ('S','I'):
        add('| '+A+' | '+contract+' | '+' | '.join(' / '.join(str(prices[A][contract][str(m)][str(L)]) for L in (15,14,13,12)) for m in (20,16,14,12))+' |')
add("""
## PROJECTED walk costs in millions

The unmodified heuristic_costs provides T and the persistent and temporary resource totals. The score is (T+2P) Q λ_eff with Q=405 here. P includes B0, every dense leader, the first planted batch as a dense transition and the priced internal followers. P7 uses 4×20 and 3×16, P9 uses 5×20 and 4×16, P11 uses 4×20, 4×16 and 3×14. P11x replaces the 14s with 12s. L refers to all internal followers in these columns. The file projected_walk.json also lists P7/P9, last-three-only L12, every independent scenario and lambda thresholds.

The three base lambdas come from this run's raw replay. The 15/95/29 value is the lower of #147's two passing controls. The other three use the #153 scenario value 46.94. Dense costs use #156 assumptions at 1408/1473, #143 table values at 1406/1501 and this run's two generic controls at 1219. The loader family, dense pricing and unchanged lambda are conditional. No chemistry fit below enforces L14/L13/L12. Even L15 has no new passing chemistry.

| Shape | B0 / dense | λ_eff | P11 I15 | S15 | S14 | S13 | S12 | P11x S12 |
|---|---|---:|---:|---:|---:|---:|---:|---:|""")
for name,item in walk.items():
    add('| '+shape(name)+' | '+' / '.join('%g'%v for v in item['dense'])+' | %.6f | '%item['lambda_eff']+' | '.join('%.4f'%score(name)[k]['M'] for k in ('P11_I_L15','P11_S_L15','P11_S_L14','P11_S_L13','P11_S_L12','P11x_S_L12'))+' |')
add("""
## Raw FCIDUMP chemistry

The packed solver uses exact rank-two H2 residual updates for shortlisted one-word edits. The derivative ranks candidates among every free column, including B0–B3. Every accepted move reduces the actual H2 norm at fixed W, checked against a complete residual rebuild. H1 uses solve_one, reprojects its proposed rows to the grid, pins the 64–79 bank to H2's residues, and keeps the lower-error locked proposal or warm start. Subsequent polish_one and absorb_one protect the planted words. Coupled CPU fits use the #147 W and offset solver with H2_I = o + ΣW. Normal trials use 16 then 20 coupled iterations, with 70 then 140 on the deeper B14 m20 control. These are local searches.

The first sweep ranked transition-compatible DP schedules by finite-data H2 cost, with Schur ordering allowed. The second sweep chose among the four interleaved orders alone. Each covered four single batches and six multi-batch suffixes for all three shapes. Both contracts were tested on the multi-batch cases. Single batches have only one H choice and were evaluated once. Additional trials forced the first listed profile at each m. The final leaf study used separate W-only optimization and three coupled repair rounds.""")
add(f"\nThe 108 regular and forced trials accepted {cs['accepted_swaps']:,} H2 one-word moves, including {cs['b0_b3_swaps']:,} in B0–B3. There were {cs['rank_checks']} actual internal transition checks and {len(cs['rank_exceptions'])} rank exceptions. Individual receipts, exact moves and protected widths are in chem_strike_v158.json.\n")
add("""**Interleaved sweep** with raw e1 / e2 in mHa. I and S refer to the dither contract.

| Suffix | 11/127/37 | 11/127/35 | 12/111/35 |
|---|---:|---:|---:|""")
for suffix in ['B14m20_I','B14m16_I','B14m14_I','B14m12_I']+[t+'_'+c for t in ('S2','S3','S5','P7','P9','P11') for c in ('I','S')]:
    add('| '+suffix+' | '+' | '.join(pair(met(n+'_'+suffix+'_inter')) for n in NAMES)+' |')
add("""
S2/S3/S5 mean the final two, three or five batches at m20. The following **forced** B14 profiles deliberately spend heavily on terminal lanes.

| m | 11/127/37 | 11/127/35 | 12/111/35 |
|---|---:|---:|---:|""")
for m in (20,16,14,12):
    add('| '+str(m)+' | '+' | '.join(pair(met(n+'_B14m'+str(m)+'_I_forced')) for n in NAMES)+' |')
add("""
**Exact terminal subset search.** The alternative B14 DP may skip any terminal edge or take it at p=0..6. It tracks selected count and total planted bits, minimizing the independent finite-data H2 objective over all five-terminal choices. A terminal split has no later descendant to change its signed tick when changing lanes. All three global optima in this restricted class chose 22222. Matched W fits use #156's 80 + 320 W and 18 + 48 offset iterations. Then solve_one, protected repair, absorb_one and three coupled rounds use 100, 110 and 160 iterations at increasing H1 weights. The #156 11/127/37 reference gave 89.688971 / 27.282397 mHa.

| Base | Matched W | Round 1 | Round 2 | Round 3 |
|---|---:|---:|---:|---:|""")
for n in NAMES:
    add('| '+shape(n)+' | '+' | '.join(pair(data['leaf'][n+'_'+lab]['raw']['metrics']) for lab in ('matched','round1','round2','round3'))+' |')
add("""
The unmodified raw_check.run accepted all original controls and rejected every candidate. Both errors must be at most 20.0 mHa, E_gap must exceed 3.914898, Lambda must exceed 49 and the gap must be in domain. Input FCIDUMP SHA-256 is e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd. These failures rule out this direct recipe on the tested inputs. They do not prove that training a new continuously optimized tree is infeasible.

## Reproduction

Run in this directory with the sibling Apache chemistry sources and installed Windows Kickmix. Use Python with -B and assertions enabled. The working-set guard, thread limits, local temp paths and GPU import block are in guard143.py and common150.py. The steps below use one worker at a time. Cached artifacts are hash checked by the ledger. For a fresh measurement use a separate empty sibling workspace with the scripts, LICENSE, NOTICE and the three packed files chem/raw.npz, chem/raw.json and chem/eri.npy.

~~~powershell
python -B analysis158.py
python -B summary.py
python -B bounds.py
python -B validation.py
python -B emit.py 1219 1311 1406 1408 1473 1501
python -B dense.py
python -B recheck.py
python -B strike.py
python -B inter.py 11_127_37 11_127_35 12_111_35
python -B replay.py
python -B inventory.py
python -B extreme.py
python -B leaf.py
python -B ledger.py
python -B chart.py
python -B report.py
~~~

The ledger pins upstream source hashes in results.json. The proof and fixture directories retain circuit bytes, inputs, seeds, method metadata and negative tests. The SHA256SUMS.txt manifest covers the retained files except itself. The chart in comparison.html is self-contained.
""")
Path('REPORT.md').write_text('\n'.join(lines),encoding='utf-8')


