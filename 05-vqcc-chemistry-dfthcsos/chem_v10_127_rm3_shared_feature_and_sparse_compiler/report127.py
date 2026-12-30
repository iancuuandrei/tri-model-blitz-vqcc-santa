# SPDX-License-Identifier: Apache-2.0
"""Create readable tables directly from the audited receipts."""
import safe127 as sf
from pathlib import Path
import json
from statistics import mean
z=json.loads(Path('results.json').read_text())
s=z['summary'];m=z['models'];c=z['circuits'];chem=z['chemistry'];fits=z['fits'];exact=z['exact']
out=[]
def p(t=''):out.append(t.strip()+'\n')
def table(head,rows):
    head=head.split('|')
    box=['| '+' | '.join(head)+' |','|'+'|'.join(['---']+['---:']*(len(head)-1))+'|']
    for row in rows:
        assert len(row)==len(head)
        box.append('| '+' | '.join(map(str,row))+' |')
    p('\n'.join(box))
def show(num):return f'{num:,.3f}'
def pct(v):return f'{v*100:.3f}%'
def price(v):return f"{v['price_if_repeated']['score']/1e6:.3f}"
def batch(a,name):
    return min((v for v in chem.values() if v['A']==a and v['case'].startswith(name+'_batch')),key=lambda v:v['refit']['e2'])
def nr(a,j,r):return c.get(f'n_{a}_{j}_{r:02}')
def sp(kind,t):return c[f's_{kind}_{t}']
def cc(q):return '—' if q is None else str(q['ccx'])
def vals(v):return f"{v['e1']:.3f} / {v['e2']:.3f}"
aaa=[1588,1501,1219]
p('<!-- SPDX-License-Identifier: Apache-2.0 -->\n# Seat 127 · Shared Boolean features, narrow words and sparse supports')
p(f"""**No new chemistry-qualified score.** {s['verified']} real KMBs passed the unmodified Windows simulator, totaling {s['total_shots']:,} shots across both directions. The largest loader used {s['max_Q']} qubits. Model projections hold λ fixed at the original normalization. None of the synthetic projections qualify as a challenge result.

1. **REVISE shared features.** GO for the zero-write polynomial implementation. KILL the tested RM3 chemistry replacements. No effective plane on any primary table admits exact degree three. The best isolated replacement still has {min(t['refit']['e2'] for t in chem.values() if '_batch' in t['case']):.3f} mHa two-body error.
2. **REVISE sparse and narrow loading.** At A=1588, rank 6 costs {cc(nr(1588,5,6))} CCX for J=5. At 80% per-edge sparsity the clustered support costs {cc(sp('prefix',800))}, a shared scattered support {cc(sp('scattered',800))}, and independent masks {cc(sp('independent',800))}. Ask for actual transition supports and ranks before promising savings.
3. **KILL completion and J=2 as standalone routes.** Optimal ANF completion removes degree eleven. Degree ten is forced. The J=2 dense cache fits, but 38 calls cost too much. The official preparation model gives Q=369 at 24/63/24 and J=2.

[Measurements and seeds](results.json) · [KMBs and targets](kmb/) · [Saved refits](chem/) · [Interpolation witnesses](exact/)

### Evidence standard

**VERIFIED** means an actual emitted KMB was reloaded with the unmodified dfthcsos.scoreinfra.circuits module and passed recover_words_from_circuits in both directions. Each legal address received 64 independent shots per direction in eight groups of eight or four of sixteen. Each invocation used a distinct seed from the KMB hash. The official method checks registers, repeatability, phase, scratch, selection and reverse clearance. Target equality and the measured two-way count were checked on every invocation. All CCX are unconditional. Z_POW, phase, scratch and word errors were zero. There were {s['mutations']:,} rejected mutations, including {s['native_mutations']} native faults. Remaining tests were symbolic, including deletion of a CCX and a phase repair from each decoded program.

The formal check represents each output as a distinct input variable XOR an address truth table. Nonlinear controls and HMR never depend on public words. Before each new measurement the previous random phase coefficient must vanish identically across all 2,048 addresses. Scratch is clean, selection is restored and output deltas agree on legal addresses. Thus the logical XOR operation is unitary and self-inverse for arbitrary input words, with measurement-assisted cleanup. The implementation uses HMR and feed-forward as requested. It is not a measurement-free gate list.

All circuits are tested as isolated zero-to-delta loaders. For both complete D=180 families, all 15 deltas were also XOR accumulated and compared against the fitted words. No claim of a full official submission run is made. **PROJECTED** means a model price for a repeated cost at a frozen baseline λ. Some fixtures cannot occur as the final padded transition. No 75-angle family is inferred from a single synthetic loader.
""")
p('## 1 · Shared features')
p("""Cache the 55 pair products of the selection bits. Each cubic costs one additional product using a cached pair and one address bit. A triple of arbitrary linear forms also works. The first two multiply to an XOR of retained quadratics and affine terms. Compute that combination into a quadratic pivot, dress a linear pivot with the third form, and undo both after the cubic is released. Each output contribution uses only X or CX. For an AND ancilla, HMR outcome m contributes a phase (-1)^(mxy), canceled by CZ conditioned on m. Retaining the pairs and streaming one cubic at a time takes at most 56 scratch qubits. D counts nonlinear products, including the 55 quadratic parents. Full RM3 needs 220. Smaller D values name subspaces.""")
table('D|A=1588 CCX|A=1219 CCX|write CCX|loader Q|24/63/24 M projected|24/63/20 M projected',[
    (d,cc(c[f'rm_1588_{d:03}']),cc(c[f'rm_1219_{d:03}']),0,c[f'rm_1588_{d:03}']['Q'],price(c[f'rm_1588_{d:03}']),f"{m['1588c20_5']['Q']*m['1588c20_5']['lambda_eff']*(m['1588c20_5']['fixed']+30*d)/1e6:.3f}") for d in [55,120,150,165,175,180,220]])
p("""The first two columns of CCX counts are VERIFIED on seeded unrestricted 35-bit fanouts. The retained D=180 fits of A=1588 and A=1501 also produced 15 VERIFIED transitions each, with 180 CCX and Q=102 throughout. All 30 use zero output CCX. The full-pass gate sum is 2,700 per family. The 24/63/20 projection borrows λ from 24/63/24 and lacks a corresponding refit.

### Expressivity and chemistry

A=1501 is the 15/95/29 margin table because 76 + 15×95 = 1501. The #106 diagnostic has 1588 addresses. All rotations use the original order, seven-bit words and angle πw/64. Planes below run from bit 5 to bit 0. Bit 6 XOR bit 5 is preserved. It is zero on both #106 controls. It varies on the inherited 1219 control, so that table would require a separate carrier circuit. The price of a pure polynomial loader does not include that additional carrier. The top-b tests retain all lower bits exactly, simulating a perfect residual loader. No hybrid gate price is claimed.

The exact test solves the punctured interpolation problem. For approximation, greedy local search flips ordinary or translated monomials with a Hamming objective over legal rows. The adaptive spaces retain all quadratic parents, rank ordinary and 260 candidate random linear-form triples by residual gains, then greedily retain independent directions. Each triple is a GL(11,2) image of an ordinary cubic. No unused row contributes to the objective. Exact minima of the nonlinear nearest-codeword problem are unknown. All interpolated degrees and all reported errors of the selected words were computed directly.""")
rows=[]
for a in aaa:
    for name in ['rm2','rm3','150','165','180']:
        x=fits[f'{a}_{name}']
        rows.append((a,name,x['rank'],x['shears'],*[f'{100*t/(75*a):.2f}' for t in x['plane_errors']]))
table('A|fit|legal dimension|sheared triples|bit 5 % wrong|4|3|2|1|0',rows)
p("""For e₂, pack the lower triangle of each normalized ray projector with √2 on off-diagonal entries, form X as Wᵀ times the stacked projectors within each group, then accumulate 1000‖XᵀX−M‖F in FP64 panels. M is #106’s pinned, read-only memory map of the shifted target. For e₁, subtract the offset contraction from the pinned one-body base, diagonalize, assign eigenvalues to the 76 submitted rows by maximum absolute overlap and evaluate the Frobenius residual in mHa. The control offset equals H2_I minus the sum of W over bases. The three original error pairs agree with the prior raw receipts. There was no new FCIDUMP parse.

Each W refit whitens the within-group projector span and solves the exact conditional rank-C positive-semidefinite approximation by retaining the largest C positive eigenmodes of the projected residual. Six alternating sweeps were allowed for single batches and eight for whole tables. This is a finite block-coordinate refit. Global optimality is unknown. A least squares offset preserves the original one-body target as closely as possible in the new span. Energy and λ were not optimized. An error pair alone cannot certify feasibility. Both errors must be under 20 mHa for the requested test.""")
rows=[]
for a in aaa:
    for tag in ['baseline','rm3_top2','rm3_top3','rm3_top4','rm3_top6','rm2_top6','150_top6','165_top6','180_top6']:
        t=chem[f'{a}_{tag}']
        rows.append((a,tag,vals(t['original_W']),vals(t['refit']) if tag!='baseline' else '—'))
table('A|all 75 angles|original W, e₁ / e₂ mHa|refit e₁ / e₂ mHa',rows)
p("""### One batch at a time

Replace five absolute angles in exactly one batch. The neighboring XOR transition changes as well. The one-batch result does not imply a free neighboring transition. Every column below gives e₁ / e₂ in mHa after the refit. Batch indices start at zero.""")
for a in aaa:
    table(f'A={a} batch|RM3|D=180',[(k,*[vals(chem[f'{a}_{name}_batch{k:02}']['refit']) for name in ['rm3','180']]) for k in range(15)])
if z.get('bounds'):
    p("""### Independent W-free test on the selected words

For any W, each column of XᵀX must lie in the span of the two-body ray projectors. Restrict M to its 76 diagonal-pair columns and project them onto that full span without enforcing rank C or the group restrictions. The orthogonal residual is a lower bound on e₂. Cholesky solves use Gᵢⱼ=(uᵢ·uⱼ)². These FP64 estimates are independently replayed from the saved words. They are numerical bounds on the displayed fixed fits, with no bound on other RM3 approximations. The ledger records normal-equation residuals and minimum pivots.""")
    table('A and fit|e₂ bound mHa|replayed e₂ mHa',[(k,show(v['lb_mHa']),show(v['replay']['e2'])) for k,v in z['bounds'].items()])
p('## 2 · Narrow and sparse loaders')
p("""### VERIFIED narrow CCX per loader

Each test projects the first real transition to r active physical bits, taking bit 5 across the J lanes, then bit 4, and so on. Every other bit is zero. The measured mixed output rank at split 16 equals r. These are actual projected deltas, with no assertion that the changed chemistry passes. A dash means unmeasured or beyond the available six effective bits per lane. Each cell reports CCX followed by loader Q.""")
def cell(x):return f"{x['ccx']} / {x['Q']}" if x else '—'
for a in [1588,1501]:
    ranks=sorted({v['details']['r'] for n,v in c.items() if n.startswith(f'n_{a}_')})
    table(f'A={a} rank|J=5|J=4|J=3'+('|J=2' if a==1588 else ''),[(r,*[cell(nr(a,j,r)) for j in ([5,4,3,2] if a==1588 else [5,4,3])]) for r in ranks])
p("""Two fresh compilers compete per fixture. A 5+6 split stores the legal high ANF basis. In a 4+7 split, the high address has five label bits and two class bits y,z. Up to four labels need a joint yz term. Given two label functions B,C, one product (y⊕C)(z⊕B) plus the cached yz and BC corrections generates yB⊕zC. XOR gates build the label combinations. The binary sequence of required high controls is reduced to distinct first and last uses by paired basis changes. The compiler segments a sequence that overflows available scratch. This is a feasible streaming schedule. No optimality claim applies. For either split, paired low terms LᵢHᵢ and LⱼHⱼ use (Lᵢ⊕Hⱼ)(Lⱼ⊕Hᵢ) with pure low and high corrections.

### PROJECTED thresholds and uniform widths

The official SpinFreeData_V1 model uses N=76, χ=10, β=7. T₀ is outer plus inner state preparation and Givens. Q is the sum of persistent state-preparation qubits and 7J, plus the maximum of the two preparation temporary counts and actual loader scratch. Preparation dominates even with all 128 loader qubits used. A full pass P is priced at λQ(T₀+2P). For target S the largest integer P strictly below target is ceil((S/(λQ)−T₀)/2)−1. Uniform bounds divide by ceil(75/J) and round down.""")
table('A|J|scratch|loaders|total Q|T₀|λ|pass <185M|uniform <185M|<190M|<195M',[(a,j,117-7*j,mm['loaders'],mm['Q'],mm['fixed'],f"{mm['lambda_eff']:.9f}",mm['pass_limits']['185'],*[mm['uniform_limits'][t] for t in ['185','190','195']]) for a in [1588,1501,1219,'1588c20'] for j in ([5,4,3,2] if a in [1588,1501] else [5]) for mm in [m[f'{a}_{j}']]])
p("""Per-lane uniform effective width b uses r=Jb. Entries are measured loader CCX and projected millions if that cost repeats on every call. The actual last transition must clear any previous padding lanes. These repeated prices serve as a comparison at matched density.""")
def pc(q):return '—' if not q else cc(q)+' / '+price(q)
table('A|J|1 bit|2 bits|3 bits|4 bits|6 bits',[(a,j,*[pc(nr(a,j,j*b)) for b in [1,2,3,4,6]]) for a in [1588,1501] for j in ([5,4,3,2] if a==1588 else [5,4,3])])
p('Rank thresholds below use the largest measured r passing each cut on A=1588. These apply to the particular projections and the compiler search in this directory.')
def maxrank(j,cut):
    return max([r for r in range(1,6*j+1) if nr(1588,j,r) and nr(1588,j,r)['ccx']<cut],default='—')
table('J|largest r under 120 CCX|under 160|under 185M|under 195M',[(j,maxrank(j,120),maxrank(j,160),*[maxrank(j,m[f'1588_{j}']['uniform_limits'][q]+1) for q in ['185','195']]) for j in [5,4,3,2]])
p("""### VERIFIED sparse CCX per loader at J=5

The support is the **XOR delta**. Two equal-size disjoint nonzero supports on consecutive absolute words can double it. Each active word is a reproducible uniform draw in 1…63, with bit 6 zero. Prefix means all five lanes share contiguous active rows from address zero. Scattered means shared randomly permuted support. Independent means separate permutations for the five lanes. Edge means a single active lane with scattered support and four zero lanes. No physical locality is inferred. Each cell gives CCX / projected millions.""")
kinds=['prefix','scattered','independent','edge']
table('target zeros|active per edge|prefix|scattered|independent|one edge|independent union rows',[(f'{t/10:g}%',sp('prefix',t)['details']['edge_active'],*[pc(sp(k,t)) for k in kinds],sp('independent',t)['details']['support']) for t in [500,750,800,850,900]])
p("""The prefix implementation decodes only occupied banks using a pruned binary tree. A split produces one child by AND and the other by XOR with the parent. Dependent scratch columns can be folded into later tree columns, measured and regenerated before cleanup. This frees the final low-monomial slot at 80 active banks. Paired low writes then close the entire loader. For scattered rows the minterm path keeps the 32×50 low and high bases and charges one AND per occupied address, fanning it out with CX. A dense fallback competes when supports are broad. These are method-specific thresholds. Other layouts or compilers may do better.""")
rows=[]
for kind in ['prefix','scattered','independent']:
    probes=sorted([v for key,v in c.items() if key.startswith(f's_{kind}_k')],key=lambda v:v['details']['edge_active'])
    for lim in ([155] if kind=='independent' else [120,155,160]):
        win=max((v for v in probes if v['ccx']<lim),key=lambda v:v['details']['edge_active'])
        k=win['details']['edge_active']
        loss=next(v for v in probes if v['details']['edge_active']==k+1)
        assert loss['ccx']>=lim
        rows.append((kind,'185M' if lim==155 else f'{lim} CCX',k,pct(1-k/1588),pc(win),pc(loss)))
table('support|strict cut|largest active k|minimum zero fraction|k CCX / M|k+1 CCX / M',rows)
p("""Boundary pairs were simulated independently. The prefix transition near 80% is a scratch-capacity step from a four-row to an eight-row bank. For the shared scattered minterm method each new address adds a product. For independent masks the union size is monotone in k because seeds and permutations are fixed. The 185M threshold uses the primary frozen λ and J=5. The percentages round the exact ratio (1588−k)/1588.""")
p('## 3 · Exact completion and the two-lane test')
p("""Legal addresses form a down-set under bit inclusion. For every legal mask u the unique binary ANF coefficient is the XOR of values on submasks of u, all legal. No unused value can change it. Ordering numerically makes the evaluation matrix unit lower triangular, including the square tail block. Set every illegal coefficient to zero and solve the free values by the inverse subset transform. This simultaneously minimizes the ANF degree and the number of nonzero masks for this address basis. The saved completions were inverted and every legal word checked. A linear address shear applied to the full Boolean cube preserves degree, so it cannot make an exact degree-three extension possible.

In a split with m low values, transform both dimensions. H is the rank of the high coefficient rows after dropping constant and linear high terms. H mixed also excludes the pure-high low column. This measures a linear cache dimension, not a universal nonlinear lower bound. Only the final legal bank can be partial. Project the complete rows onto its fixed coordinates and solve the GF(2) membership system. If consistent, copy the witnessed whole linear combination. Otherwise pay one extra rank. All further high coefficient rows may be zero. The results are exact minima for each stated flattening separately. M is mixed output rank. These rank objectives need not share one completion.""")
ids=['1588','1501','1501_compressed','1219','1473']
def span(nums):
    a,b=min(nums),max(nums)
    return str(a) if a==b else f'{a}–{b}'
table('source A|free rows|RM3 dimension|exact planes / 450|degree zero pad → min|4-flat bit lower bound|greedy RM3 errors',[(a,v['values_free'],v['RM3_dim'],sum(v['RM3_exact_by_bit']),f"{v['zero_padding_degree']} → {v['extension_min_degree']}",sum(v['flat_lower_bounds']),sum(fits[a+'_rm3']['plane_errors']) if a+'_rm3' in fits else '—') for a in ids for v in [exact[a]]])
p("""The error lower bound sums, separately for each plane, the best disjoint coordinate 4-flat parity count. Every odd flat needs at least one flip because a restricted cubic has even XOR. This certifies a floor without assuming the greedy Hamming fit is optimal. The #100 numerical input has 1473 rows, giving 575 unused addresses. Both #106 margin and compressed controls have 1501 rows.""")
rows=[]
for a in ids:
    for size in ['16','8']:
        u=[x[size] for x in exact[a]['batches']]
        rows.append((a,size,span([t['zero_value_H'] for t in u]),span([t['all']['min_H'] for t in u]),span([t['mixed']['min_H'] for t in u]),sum(t['all']['zero_tail_ANF']-t['all']['min_H'] for t in u),sum(t['mixed_output_rank'] for t in u)))
table('A|m|H with zero values|min H|min H mixed|Σ extra rank saved vs zero tail ANF|Σ M',rows)
p("""The min-H column is the range across the 15 transitions. The sum of extra rank saved compares the optimal completion against setting unused ANF coefficients to zero. A difference from padding **values** with zeros can be artificial. Per-transition ranks, witnesses and extension digests are recorded in results.json.

At A=1588 every H16 remains 92. Every H8 admits a one-axis reduction to 189. At A=1219 the corresponding minima are 69 and 143. The #100 single-row tail does allow H16 to drop by one per transition relative to zero ANF padding. The final bank always adds at most one row, so this completion step alone can save at most one dimension per split per transition. These are linear dimension gains. No CCX saving follows without a new physical circuit.

### J=2 VERIFIED on A=1588

At J=2, all 103 scratch slots are available. The dense projection keeps the equivalent of 100 bank values in a basis with free affine coordinates. No high refill is needed. The rank-6/7/8 probes use projected first-batch values with follower-like rank. They are not actual trained followers.""")
table('rank|J=2 CCX / Q|projected pass|projected M|J=4 CCX / M|J=5 CCX / M',[(r,cell(v),v['price_if_repeated']['pass_CCX'],price(v),pc(nr(1588,4,r)),pc(nr(1588,5,r))) for r in [6,7,8,12] for v in [nr(1588,2,r)]])
p("""The extra calls overwhelm the per-loader advantage. This comparison settles the tested width schedules, without asserting a universal lower bound on two-lane synthesis.""")
p('## Provenance and reproduction')
p(f"""Windows x64 CPU only. Python {z['metadata']['python'].split()[0]}, NumPy {z['metadata']['numpy']}, native Kickmix 1.0.0. The enforced maximum working set was {s['OS_hard_cap']:,} bytes. The largest observed worker peak was **{s['max_peak']:,} bytes**, with {s['peak_simulation']:,} in retained native checks and {s['peak_chemistry']:,} in refits. Counts come from the Windows peak working set counter. No WSL, GPU, external upload or process manipulation was used.

Original code is Apache-2.0. Numerical sources are local #106, #100 and the 1219 hybrid input listed by #115. The latter is inherited, including the Apache numerical ancestry described in NOTICE. Its angle-word byte hash is {exact['1219']['words_sha']}. This is a clean-room compiler test using those fixtures. The inherited chemistry is not a new independent training run. See [NOTICE](NOTICE), [LICENSE](LICENSE), [input pins](results.json) and [the runner](run127.ps1).

Run from this directory with the original sibling input paths, official verifier, and Windows native extension available. The runner sets the single-thread environment before imports and keeps temporary files here. A rerun refreshes only this seat's outputs.

~~~powershell
Set-Location -LiteralPath '{sf.HERE}'
.\\run127.ps1
~~~

Detailed per-circuit receipts, isolated expected deltas, exact GF(2) witnesses and FP64 inputs are retained with the programs. The most useful next measurement is the union support and mixed rank of each **consecutive transition** after physically motivated ordering. Nothing here establishes a chemistry-qualified route under 185M.""")
Path('REPORT.md').write_text('\n'.join(out)+'\n',encoding='utf-8')
