# SPDX-License-Identifier: Apache-2.0
from tables80 import js,csv,costs,MAIN,Path
def load(file):
    with open(file,encoding='utf8') as f:return list(csv.DictReader(f))
def md(header,rows):
    row=lambda r:'| '+' | '.join(map(str,r))+' |'
    return '\n'.join([row(header),row(['---']+['---:']*(len(header)-1))]+[row(r) for r in rows])+'\n'
def fmt(x):return f'{float(x):.3f}'
def run():
    chem=load('chem_expressivity_76o.csv');fr=load('bit_tied_compiler_frontier.csv')
    cases=['R11B','B28']
    def cr(c,name,s,lock='nearest_7bit_W_refit'):
        return next(v for v in chem if v['case']==c and v['topology']==name and int(v['stage'])==s and v['lock']==lock)
    out="""# FeMoCo V7 | Cartesian and reversible compiler study

**No new chemistry-passing record.** The exact #78 strict11 table passes the mathematical checks and costs **4,039 CCX/pass, 286.770217M** in the best circuit emitted here. The comparison point is 277.677784M. Among ten complete Cartesian chemistry tests only one had a conditional cost below 243M. The T3 chart on 11/127/37 costs 3,028 CCX and gives **913.100 mHa** at seven bits. The best new tied fit across the search still gives **93.893 mHa** after progressive locking.

**Decision for #81.** Retain 11/127/42 as the control. Test a learned 22-column, six-low-feature transition on the last batch before extending it across the eleven followers. A connected 2,806-CCX circuit exists with the original first four batches and exact M8 gauge. Its hand-projected table fails at 5,787.35 mHa. Stop early if a one-batch joint lock cannot recover chemistry. See the [GPU spec](V7_GPU_SPEC.md).

The reported model uses λ_eff × Q × (T_nl + 2 CCX_pass). Costs for failed and synthetic tables are **conditional at λ_eff=46.94**. The unchanged-CCX shape sensitivity uses the measured strict11 normalization. Failed chemistry gives no finite official score. No salt, release binary, upload or GPU was used. All counts are constructive upper bounds.

## 1. Audit of strict11

The input SHA-256 is 505b7b61e3e334de4aae98a11786b43f290feacb789802313b54a505ccce346b. The post-sign words match the saved hash be3e0f244fc810097cb513eca6a1182fb93fdd99ea8695c7fed671edd4972679 byte for byte. The unmodified angle-word evaluator gave **19.709327 / 19.530649 mHa**, λ_eff **46.9323337705202**, Λ **283.2720747** and gap **3.914912** before and after the rewrite within rounding. Q=407, T_outer=364, T_inner=4,621, T_givens=1,950 and T_nl=6,935.

The five saved controls change across **48, 50, 44, 38 and 43** of the 92 complete half-bank pairs. They cannot serve as five pure-M16 controls. Physical m16 is 35,30,30,30 then eleven 24s. Every follower has L16=15. None has the three low checks. A direct 4+7 split with the mixed control wires excluded costs 295 per follower and **4,357 CCX/pass, 298.918745M**. The first four M8 leaders cost 286, 276, 275 and 275.

The cheaper construction unfolds the 24 independent M16 columns on M8. Write each dependent column as their XOR plus a pure M16-high and a pure M16-low function. Splitting the latter into two halves leaves an M8-low function plus address bit 3 times the difference of the two halves. Those corrections have rank 5 or 6. The 24 main columns cost 84 writes and the correction costs 5 or 6. The exact M8 gauge is usable throughout. [Trace ledger and metrics](f11_strict11_audit.json)

| Loaders | CCX per loader | Subtotal |
|---|---|---:|
| 0–3 | 286, 276, 275, 275 | 1,112 |
| 4–14 | 266, 265, 266, 266, 266, 266, 266, 266, 267, 266, 267 | 2,927 |

At the measured λ the strict upper bounds on CCX/pass for 277.677784M, 270M, 243.73M, 243M and 195M are **3,800, 3,600, 2,912, 2,893 and 1,636**. The deficit to beat #61 is 239 CCX. Holding 4,039 CCX fixed would give 275.933M at C=37 and 279.773M on 10/127/43. These are shape sensitivities. In an actual 42→37 copy truncation at fixed words, projecting each X onto its first 37 singular directions gave 28.012 mHa. After 25 exact W block sweeps the result was 24.648 mHa, e₁=96.030 mHa and λ_eff=63.280. [Copy ablation](results/C37_ablation.json) · [Thresholds](results/shape_sensitivity.csv)

## 2. State preparation

The [23,036 exact budget rows](cost_shapes_exact.csv) cover B in 63, 64, 95, 96, 127 and 128, every positive R with 76+RB≤2048, C from 1 to B, and J=5,6. The smaller-C rows describe costs alone. Q shares temporary preparation and angle workspace. The strict integer cap is ceil((target/(Qλ)−T_nl)/2)−1. The table uses J=5 and λ_eff=46.94. Separate columns give caps at 46.93.

"""
    out+=md(['R/B/C','A','Q','Outer','Inner','Givens','T_nl','<243M','<220M','<195M'],[['/'.join(map(str,shape))]+[costs(shape)[k] for k in ('A','Q','T_outer','T_inner','T_givens','T_nl','CCX_max_243','CCX_max_220','CCX_max_195')] for shape in MAIN])
    out+="""
A 127-row block straddles pairs and quads. A multiple of four keeps quads aligned because 76 mod 4 is zero. Even for B divisible by eight, 76 mod 8 is four. The first two-body octet is partial and octets can straddle later ρ boundaries. The experiments use absolute addresses, preserve each W row within its original ρ, and allow shared parameters across a boundary. Exemption applies to exactly 0..75.

## 3. Verified follower costs

The [690 selected cells](bit_tied_compiler_frontier.csv) are projected transition fixtures. The 324 partial cells have a second sparse implementation. Only compatible verified alternatives compete within each cell. The full five-lane width is 30. Six lanes have **36** payload bits, so the CSV includes 36 as well as the matched ranks. When the free bits consume the entire requested m, tied columns have only high offsets. Input and output ranks are over GF(2). Physical M16 rank is reported separately from the virtual bank rank. All costs include the physical scratch and phase cleanup.

For t tied bits, split the address into h, p remaining low bits and t fine bits. For the first E=ceil(76/2^(p+t)) banks append the nonzero fine values as extra high rows. Encode those rows with a reversible comparison and gated address bits. The partial bank still receives the exact tied two-body data. This costs H+E(2^t−1) virtual high rows. For two or three tied bits the benchmark uses M32-constant controls, a valid restricted choice of M16 gauge. The real T3 chain instead retains the actual M16 gauge and excludes incompatible high controls. The partial-MSB variant rotates the tied bits to the top of the low bank, applies the dense core and writes a sparse correction on the first 76 rows. CX-bracketed output fanout uses no temporary target.

### One constructed transition per cell

P1 and P2 tie all rows. E1–E3 exempt one-body rows. The last six columns exempt one-body rows and show partial ties as tied-address-bits / tied-MSBs. The inputs come from #74 and #60. Shorter shapes are slices and longer shapes are extended samples. Rows of this table are circuit fixtures only.

"""
    rr=[]
    for n in [1219,1346,1473,1484,1840,1868]:
        for j in [5,6]:
            for m in ([18,22,24,30] if j==5 else [18,22,24,30,36]):
                items=[r for r in fr if (int(r['A']),int(r['J']),int(r['m16']))==(n,j,m) and r['family']!='fused']
                assert len(items)==11
                rr.append([n,j,m]+[r['ccx'] for r in items])
    out+=md(['A','J','m','P1','E1','P2','E2','E3','1/3','1/4','1/5','2/3','2/4','2/5'],rr)
    out+="""
### Low-check and paired-plane fusion

For D=Bₖ XOR Bₖ₋₁ remove additive row and column terms. The two measured dimensions m and L are the output and low unfoldings of the remainder. For L=12 enforce three disjoint four-sums on (0,1,8,9), (2,3,10,11) and (4,5,12,13). These eliminate three directions specifically in the second phase. The eight first-phase slices use four scratch products and the #77 beam solver. The second phase uses seven scratch products and contracts the surviving planes with #79. A single high cache spans both phases. Tail cells have an additive completion. L=6 here uses a separate single-phase rank-six fixture with all eleven low products. The next section uses a more efficient structured basis. A projection does not prove that a permutation of the original words exists.

"""
    rr=[]
    for n in [1219,1346,1473,1840]:
        for j in [5,6]:
            for L in [12,6]:
                v=[r['ccx'] for r in fr if r['family']=='fused' and (int(r['A']),int(r['J']),int(r['L16']))==(n,j,L)]
                assert len(v)==6
                rr.append([n,j,L]+v)
    out+=md(['A','J','L','m14','m16','m18','m20','m22','m24'],rr)
    out+="""
## 4. Connected experiments and depth

The six-feature chart uses the four low address bits and the products l₀l₁, l₂l₃. All 16 low labels are distinct. Pair (l₀,l₀l₁), (l₂,l₂l₃) and (l₁,l₃). The third low correction l₁l₃ is the only additional product. Hence three low products plus at most 3m paired writes and a measured high cache. The test below held all four strict11 leaders fixed, used no M16 word controls, and chose the nearest of 128 constant-plus-feature bit functions in each bank. Inactive columns had just an intercept. The chemistry columns use the original W and offsets with these altered words. Every projection failed.

"""
    rr=[]
    for m in [24,22,20,18]:
        z=js('results/anchor_'+str(m)+'.json')['summary'];v=z['quantized']
        rr.append([m,min(z['counts'][4:]),max(z['counts'][4:]),z['ccx'],fmt(z['conditional_M']),z['changed'],fmt(v['error_1']*1000),fmt(v['error_2']*1000),fmt(v['lambda_eff'])])
    out+=md(['m','Min','Max','Pass','Conditional M','Changed words','e₁ mHa','e₂ mHa','λ_eff'],rr)
    out+="""
For four leaders totaling 1,112, [the repeated-follower sensitivity](results/depth.csv) gives these J=5 cutoffs at 46.94. Each number is the largest tested m that clears the stated budget at L=12 or L=6 under that allowance. The strict11 gauge cannot simply be substituted for an M16-only control set. The smaller R shape also needs its own leaders. A dash means no tested width cleared the budget.

"""
    rr=[];d=load('results/depth.csv')
    for s in ['11/127/42','11/127/37','10/127/43','28/63/24']:
        for L in [12,6]:
            rr.append([s,L]+[max([int(v['m']) for v in d if v['shape']==s and int(v['L'])==L and v['pass_budget_'+str(t)]=='True'],default='—') for t in [270,243.73,243,195]])
    out+=md(['Shape','L','<270M','<243.73M','<243M','<195M'],rr)
    out+="""
### Synthetic all-batch paths

Each pass starts at zero and includes the initial gauge write and final zero padding. J=6 has thirteen loaders and clears the last three words. The five-lane sign-safety proof does not transfer to J=6. These circuits use synthetic words with the correct gauges, not fitted chemistry. [Detailed chain counts](results/narrow_chains.csv)

"""
    out+=md(['Shape','J','m','L','Q','First','Last','CCX/pass','Conditional M'],[[r[k] for k in ('shape','J','m','L','Q','first','last','ccx_pass')]+[fmt(r['conditional_M'])] for r in load('results/narrow_chains.csv')])
    out+="""
## 5. Real 76-orbital chemistry

The local, unmodified reference reader rebuilt the raw FCIDUMP cache. The packed target, expanded tensor and base matched the independently pinned hashes. All reported chemistry uses evaluate_dfthc_vectors for continuous rows or evaluate_dfthc_angle_words for seven-bit rows, with the fixed shifts and upper energy. The untied R11B and B28 checkpoints scored **13.05007** and **11.84540** mHa continuous. An exact zero-weight duplicate per ρ expands B28 from 63 to 64. The starting X is unchanged. [Other verified warm starts](results/warm_starts.csv)

T1 leaves 20 angles free, then ties bit 0. T2 leaves 15 free, ties bit 0 for 30 and bit 1 for 30. T3 leaves 10 free, ties bits 0–1 for 30 and bits 2–3 for 35. T4 leaves the first 20 free and ties 3, 4 or 5 payload MSBs on the last 55 angles over pairs or quads. T5 reorders physical orbitals on each topology by the normalized exchange integral |(pq|pq)| divided by the geometric mean of the self integrals. Slot swaps maximize shared subtree affinity with vertex 0 fixed. This is an integral-based clustering proxy. No chemical ligand labels were assumed.

For a fixed ρ, P contains normalized packed orbital projectors. For residual R after removing the other groups, whiten P with the positive eigenspace of PPᵀ. The top C positive eigenpairs of the projected R give the exact conditional rank-C PSD solution in that span. A relative 1e−11 numerical cutoff discards null directions. Orthogonal Procrustes aligns the copy frame. Alternate Gauss–Seidel sweeps with analytic Givens backpropagation and L-BFGS. This is a block optimum for fixed other groups, with no global lower-bound claim. The shared-parameter finite-difference test differed by 1.46e−13.

The first screen used 8+16 iterations. T4 chose an initial weighted coarse bin and retained independent fine variables in the corresponding interval. Inclusive spreads are 7π/64, 3π/64 and π/64. The early unrestricted angles were clipped to signed grid endpoints at lock, which can increase the discrete penalty. The second screen imposed signed canonical bounds during optimization for the strongest pair topologies, restarted from the same warm starts and used 16+32+48+64 iterations. The remaining-variable lock progressively froze stiff angles and repeated W refits. All one-body rows were independently optimized. The loss targeted e₂, then offsets were reprojected. λ and one-body error were measured without a joint λ-constrained recovery. Short runs and fixed bin assignments do not establish impossibility.

### Matched 24-iteration screen

Each cell gives continuous e₂ / seven-bit e₂ in mHa. T4 names use MSB count and address mask, with mask 3 meaning both low bits. [Complete 68-row chemistry ledger](chem_expressivity_76o.csv)

"""
    names=['T1','T2','T3']+['T4_'+str(b)+'_'+str(m) for m in (1,3) for b in (3,4,5)]
    def cell(r):return f"{float(r['ec_mHa']):.2f} / {float(r['e2_7bit_mHa']):.2f}"
    out+=md(['Topology','11/127/37','Clustered 11','28/64/24','Clustered 28'],[[tag]+[cell(cr(c,p+tag,2)) for c in cases for p in ['','T5_']] for tag in names])
    out+="""
### Bounded repeat and progressive lock

The 48 and 160 columns are continuous e₂. The final three columns use the best available lock at 160, including progressive refinements where marked. Errors are mHa.

"""
    rr=[]
    for c in cases:
        for t in ['T1','T5_T1','T4_3_1','T5_T4_3_1']:
            r=cr(c,t,6);z=cr(c,t,6,'progressive_7bit_W_refit') if t.startswith('T5') else r
            rr.append([r['shape'],t,fmt(cr(c,t,4)['ec_mHa']),fmt(r['ec_mHa']),fmt(r['e2_7bit_mHa']),z['additional_lock_iterations']]+[fmt(z[k]) for k in ('e1_7bit_mHa','e2_7bit_mHa','lambda_eff_7bit')])
    out+=md(['Shape','Topology','48','160','Nearest e₂','Lock steps','Final e₁','Final e₂','λ_eff'],rr)
    out+="""
### Same-table resource checks

Ten complete 15-loader circuits were emitted on the nearest-grid tables above. The progressive locks are separate numerical experiments. Each transition that changes the tying mask pays its actual bridge cost. These are exact constructions using the local general compiler. Long-bank leader optimization may improve them. [All per-batch counts](results/actual_chains.csv)

"""
    out+=md(['Shape','Topology','Stage','CCX/pass','Conditional M','e₁','e₂','λ_eff'],[[r['shape'],r['topology'],r['stage'],r['ccx']]+[fmt(r[k]) for k in ('conditional_M','e1_mHa','e2_mHa','measured_lambda')] for r in load('results/actual_chains.csv')])
    out+="""
## 6. Replay and scope

The [replay manifest](results/all_traces.csv) contains **1,368 traces**, **4,214,534 address-directions**, **153,156 HMR events** and **8,208/8,208 detected faults**. The verifier applies the same gates to each legal predecessor and successor, compares all address and word bits, checks clean scratch and cancels each independent HMR phase coefficient. Each trace received four appended faults on word, address, scratch and conditional phase plus one real CCX deletion and one real CZ deletion. This establishes reachable-state transitions and detection of those six mutations. It makes no claim about arbitrary incoming words or every possible fault. Both five-lane trees and their clustered variants passed the 32 sign assignments with no payload edits on the test set. Maximum width was 128. See [audit](audit.json).

The native Windows workers set CUDA visibility to an empty string and BLAS/OpenMP threads to one. The OS working-set hard ceiling was 444 MiB. The observed peak was 465,575,936 bytes. One unused generic 3+8 search was stopped by its own PID at that resident peak. Its private committed bytes reached 632,197,120. The requested RSS metric excludes nonresident committed memory. A bounded folded solver completed the comparison. No release binaries, salts, WSL or upload were involved.

## 7. Reproduction

Use a fresh copy under the same sota_strike parent. CPU scripts resolve their own directory and use python -B. Each native child has one compute thread. Preserve the existing proof files for comparison.

~~~powershell
$env:CUDA_VISIBLE_DEVICES=''
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:NUMEXPR_NUM_THREADS='1'
python -B prepare80.py
python -B build.py
python -B cost80.py
python -B cartesian.py R11B,B28 T1,T4_3_1,T2,T3,T4_4_1,T4_5_1,T4_3_3,T4_4_3,T4_5_3,T5_T1,T5_T2,T5_T3,T5_T4_3_1,T5_T4_4_1,T5_T4_5_1,T5_T4_3_3,T5_T4_4_3,T5_T4_5_3 8,16
python -B refine80.py T5_T1,T5_T4_3_1,T1,T4_3_1 R11B,B28 16,32,48,64
python -B measure.py
python -B lock80.py
python -B compress80.py
python -B shapefloors.py
python -B strict_leaders.py
python -B strict47.py
python -B fold80.py
python -B audit_strict.py
python -B frontier.py tie
python -B frontier.py fuse
python -B partial80.py
python -B six80.py
python -B actual80.py
python -B chains80.py
python -B anchor80.py
python -B tests80.py
python -B tables80.py
python -B replay80.py
python -B manifest80.py
python -B report80.py
python -B audit80.py
~~~

Existing run ledgers allow resumption. For a full rebuild use empty inputs, cache, proof, results and chem directories. The official files remain external and read-only. Source and checkpoint hashes are in [source hashes](source_hashes.json) and [warm start hashes](results/warm_sources.json). The portable training interface is [v7_tools80.py](v7_tools80.py).
"""
    Path('V7_CARTESIAN_BLUEPRINT.md').write_text(out,encoding='utf8')
if __name__=='__main__':run()

