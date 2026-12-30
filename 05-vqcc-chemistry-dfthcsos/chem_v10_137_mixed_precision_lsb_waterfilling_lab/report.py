# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import math,json,csv,html
W=Path(__file__).resolve().parent
result=json.loads((W/'results.json').read_text())
raw=result['chemistry'];chem={k:v for k,v in raw.items() if not k.endswith('_source')}
trees=result['tree_results'];comp=result['compiler'];cnt=result['counts'];rss=result['rss']
M=[200,225,250,275,300,325,375,450]
def width(v):
    b=v['widths']
    return ''.join(str(a) for a in b[::5]) if all(b[i]==b[i//5*5] for i in range(75)) else '/'.join(''.join(map(str,b[i:i+5])) for i in range(0,75,5))
def fmt(x):return f'{x:,.6f}'
def rows(k):return '/'.join(map(str,raw[k+'_source']['shape']))
def million(v):return f'{v/1e6:.3f}M'
def metric(k,m):return [k,*[f'{m[x]:.9f}' for x in ('e1_mHa','e2_mHa','E_gap','Lambda','lambda_eff')]]
lines=[]
def p(s=''):lines.append(s+'\n')
def table(h,d):
    p('| '+' | '.join(h)+' |')
    p('|'+'|'.join(['---']+['---:']*(len(h)-1))+'|')
    for row in d:p('| '+' | '.join(map(str,row))+' |')
    p()
best=cnt['best_mixed'];lo=comp['1588_water200'];ag=comp['1588_aggr']
k0='24_hybrid';a=raw[k0+'_aggr'];u=raw[k0+'_uniform'];co=raw[k0+'_cons'];w=raw[k0+'_batch200']
p('# Mixed-precision LSB water-filling on FeMoCo Givens trees\n')
p(f"""**KILL for the tested sub-200M route.** All {cnt['mixed']} mixed refits failed the raw chemistry gate. The lowest mixed e₂ was {raw[best]['e2_mHa']:.6f} mHa on {best}. The 200-bit synthetic family cost {lo['observed_mean_one_way_pass']:.6f} CCX/pass at 1,588 addresses, {lo['observed_mean_one_way_pass']-2840:.3f} above the 2,840 target. At the replayed 24/63/22 seed normalization that projects to {million(lo['projections']['22']['observed'])}. The aggressive schedule cost {ag['observed_mean_one_way_pass']:.6f} and projects to {million(ag['projections']['22']['observed'])}.

This verdict concerns the tested grids, trees and #131 compiler. Finite tests cannot exclude another compiler or a different trained solution. No mixed table earns a finite official score. A GPU patch was conditional on GO or REVISE, so none was issued. The CPU mixed-grid solver is in mixed.py.
""")
p('## Decisive comparisons')
p(f"Both native-tree uniform controls pass after refitting. On 11/127/37, e₂ rises from {raw['11_native_uniform']['e2_mHa']:.6f} mHa to {raw['11_native_cons']['e2_mHa']:.6f} mHa under the conservative grid. On 15/95/29 it rises from {raw['15_native_uniform']['e2_mHa']:.6f} to {raw['15_native_cons']['e2_mHa']:.6f} mHa. The same aggressive schedule on the original and reordered 11/127/37 chart gives {raw['11_native_original_aggr']['e2_mHa']:.6f} and {raw['11_native_aggr']['e2_mHa']:.6f} mHa.")
p(f"On the 24/63/24 hybrid, e₂ is {raw['24_source']['e2_mHa']:.6f} mHa continuously, {u['e2_mHa']:.6f} on the uniform grid, {co['e2_mHa']:.6f} on the conservative grid and {a['e2_mHa']:.6f} on the aggressive grid. The aggressive jump is {a['relative_to_seed']['unrelaxed_jump_ratio']:.6f}× the uniform jump. It would have to shrink by a factor of {a['relative_to_seed']['required_jump_reduction_factor']:.3f} to reach 20 mHa. The compiler misses the target even if chemistry recovers.")
loss22=raw['22_hybrid_batch200']
p(f"The 200-bit projections for 24/63/22 and 24/63/20 fall under 220M at the source normalizations. They lack a demonstrated chemistry margin. For 24/63/22 the same widths give e₁ = {loss22['e1_mHa']:.6f} mHa and e₂ = {loss22['e2_mHa']:.6f} mHa. Meeting the e₂ limit would require shrinking the jump by {loss22['relative_to_seed']['required_jump_reduction_factor']:.2f}×. The 24/63/20 continuous source has only {20-raw['20_source']['e2_mHa']:.6f} mHa headroom before quantization. No 24/63/20 mixed chemistry pass is assumed.")
p('## Encoding and verification\n')
p("""The five-lane duplicate-sign constraint leaves six independent bits per 7-bit word. The 64 legal centered values are −32 through +31. The lowest 7−b bits are zero, so each word has 2^(b−1) permitted values. The physical step is 2^(7−b) π/64. At a positive endpoint we round on the full word circle, then use an exact reverse sign rewrite. Negating a word or toggling bit 6 preserves this lattice. Each decoded row is checked up to its irrelevant global sign.

Let d = b−1. For each lane, a transition can use max(d_previous,d_current) independent columns, including columns needed to erase old low bits. The initial register has d_previous = 0. For a non-increasing sequence, the charge sums to Σd + d_first − d_last per lane. No shared random residue is required, but the boundary cost remains. A width reduction on the final batch alone saves nothing. Uniform 7 costs 450 independent columns. A total of 375 corresponds to uniform 6. The supplied conservative and aggressive examples cost 385 and 335 including transitions. The legal tree does not change the state-preparation or Givens costs, since the physical brot stays 7.

Each address count uses a seeded synthetic draw shared across the three schedules, with independent uniform six-bit samples truncated to the stated widths. Identical transitions are compiled once and replayed in every applicable family. With zero passing mixed candidates, the two requested schedules and the low-budget optimum were selected as diagnostic cases. Circuit words and chemistry words are separate. The cost estimates below hold λ_eff at the raw source value for each shape. They are conditional estimates, never scored submissions.
""")
p('## Verified compiler costs and projected scores\n')
p('The #131 compile_best_loader path used sign mode, identity map, no extra GL shears and speed38 4. Each reduced-rank L=15 transition used the available hybrid backend when the staged backend had no L=15 menu. All six full families recovered every word in both directions across four salts × 16 shots/address. The independent symbolic trajectory checks passed with zero selection, scratch, phase and word errors, zero Z_POW and peak circuit width 128. Counts include conditional CCZ operations. Expected counts use weight ½ per CCZ_IF. Observations are exact sample means, with executed integer totals and seeds in the manifests.\n')
table(['A','b₀…b₁₄','Σm','Expected','Observed','Q circuit','22 projection','24 projection','20 projection','11 projection'],
    [[v['A'],width(v),sum(x['rank'] for x in v['loaders']),v['expected_one_way_pass'],fmt(v['observed_mean_one_way_pass']),v['max_qubits'],*[million(v['projections'][k]['observed']) if k in v['projections'] else '—' for k in ('22','24','20','11')]] for v in comp.values()])
p('Score = λ_eff × Q × (T_nl + 2 × observed one-way cost). Shape keys 22, 24 and 20 refer to C in 24/63/C. Key 11 refers to 11/127/37. The break-even value is a strict upper bound for a score below 200M at fixed λ_eff.\n')
table(['Shape','Q','T_nl','λ_eff anchor','CCX break-even','λ_eff needed at 200 bits'],
      [[rows(k),z['Q'],z['T_nl'],fmt(z['lambda_anchor']),fmt(z['break_even_ccx']),fmt(z['break_even_lambda'])] for k in ['22','24','20','11'] for z in [comp[('1473' if k=='11' else '1588')+'_water200']['projections'][k]]])
p('Measured expected per-transition ranges across these draws follow. The compiler cost depends on the table and search configuration. Independent output rank is not a gate count.\n')
rates=[]
for addr in (1588,1473):
    for rank in [30,25,20,15,10]:
        x=[m['expected'] for v in comp.values() if v['A']==addr for m in v['loaders'] if m['rank']==rank]
        if x:rates.append([addr,rank,len(x),min(x),max(x)])
table(['A','Rank','Occurrences','Min CCX','Max CCX'],rates)
p('## Raw reference and controls\n')
p("""All integer tables were evaluated with the unmodified official dm.evaluate_dfthc_angle_words on the checked FCIDUMP. For continuous seeds there are no integer words. We used the official dm.evaluate_dfthc_vectors on normalized supplied rows and the exact one-body eigensystem. The 24/63/20 normalization comes from the local #113 checkpoint. These continuous measurements have no circuit pass status. In particular, the supplied 24/63/24 and 24/63/22 seeds replay differently from the estimates in the task. Hashes identify the actual files.

The raw FCIDUMP SHA-256 is """+result['raw_pins']['inputs']['FCIDUMP']+""". Both error limits are ≤20 mHa. E_gap must exceed 3.914898, Λ must exceed 49 and the radicand must be valid.
""")
hdr=['Table','e₁ mHa','e₂ mHa','E_gap','Λ','λ_eff']
table(hdr,[metric(rows(k)+(' words' if m['words'] else ' continuous'),m) for k in ('11','15','24','22','20','26') for m in [raw[k+'_source']]])
p('## Rate–distortion and legality\n')
p("""For each two-body group the calculation uses schur_fast.derivatives and schur_numpy with zero ridge. These are exact local weight-eliminated Gauss–Newton diagonals in that group. They omit cross-group reoptimization. The 76 one-body rows have verifier-fixed eigenvalues. The squared derivative of λvvᵀ is 2λ²(‖dv‖² + (vᵀdv)²) for unit v. At the ideal eigenbasis it is orthogonal to the eigenprojectors, so eliminating their coefficients would give the same diagonal. We also retained the diagonal on the matched submitted one-body rows for the two passing tables. The planning objective gives equal weight to the two squared errors. It sums ideal one-body and two-body stiffness over addresses to obtain E_k.

The variance column uses Σ E_k (2^(7−b_k) π/64)² / 12 in Ha². This is the exact value of a local independent-uniform-noise model, not the physical residual. Aggregating by edge forces every address to share the same precision. A tail fraction for individual address-angle pairs cannot be transferred to the same fraction of entire edges.

The five initial new constructions are weighted Huffman, squared-mass Huffman, a 30/70 spectral recursion, six heavy peels with spectral balance, and a full comb. The hybrid additionally searches local subtree exchanges across existing and skewed starts with cached Schur costs. Its final spectrum is recomputed by direct differentiation. Search prices approximate singular splits during topology selection. The final spectra retain their exact zero-subtree conventions. All trees pass validate. The native 24/63/24 checkpoint has no edges, so T212_refined is its existing-tree reference. The downloaded 24/63/22 and 26/63/20 use their adjacent tree.npy. The source 11/127/37 includes nonzero carriers and is re-expressed in the zero frame.

The first split must touch the root. Later root splits may interleave with other branches. For example, 0→1, 1→2, 0→3 is a valid prefix. Preserving an existing split chart requires the order of rotations sharing a live parent as well as parent-before-child. We form an event tree with the previous split at the consumed vertex as predecessor. A tree knapsack maximizes total E over every predecessor-closed prefix of size 5j. All 50 sets of maximizing prefixes nested at these boundaries. Thus one legal order realizes every prefix bound simultaneously. By summation by parts this order minimizes any nondecreasing sequence of batch variance multipliers for that fixed split chart. A second dynamic program chooses the non-increasing batch widths 2…7, accounting for the previous width and the actual XOR budget. The certificate is conditional on a fixed chart and this objective. It does not prove a global tree optimum.

The per-lane and unrestricted edge programs use the recorded fixed order, optimize each lane with its previous width as state and combine their cost frontiers by knapsack. The separate free curve spends bits on the largest marginal variance reduction without transition cost. The free rate is Σ(b−1) and the true XOR total is recorded separately. All curves include 375 and 450.
""")
a22=trees['22']['hybrid']
p(f"On the 24/63/22 hybrid, the weakest 68% of individual two-body derivatives carry {100*a22['S2']['address_angle_bottom68']:.4f}% of their sum. The weakest 51 whole edges, also 68%, carry {100*a22['S2']['edge_bottom51']:.4f}%. The following table compares free allocation with the exact monotone batch result. The free allocation ignores transitions when fitting the listed nominal budget. Its actual XOR cost may exceed that budget.")
table(['Budget','Free variance','Free actual XOR','Batch S1','Batch S2','Batch joint','Width schedule'],[[n,f"{a22['free'][str(n)]['var']:.8f}",a22['free'][str(n)]['xor_total'],f"{v['S1_var']:.8f}",f"{v['S2_var']:.8f}",f"{v['variance']:.8f}",v['widths']] for n in M for v in [a22['optimal_batch'][str(n)]]])
p('### Joint stiffness by seed and tree\n')
p('Shares are percentages of exact E mass in the lightest edges. Full precision arrays S1, S2 and original column order are in waterfilling_trees/*_spectrum.npz. The separate S1 and S2 ratios and shares, including S1_submitted for passing sources, are in results.json. All quantities below use the joint stiffness.\n')
table(['Key','Tree','Max/min','30','40','50','55','Precedence inversions'],
      [[k,t,fmt(r['joint']['ratio']),*[f"{100*r['joint']['bottom'][str(n)]:.4f}" for n in (30,40,50,55)],r['inversions']] for k,D in trees.items() for t,r in D.items()])
p('### Optimal monotone batch variance in Ha² by true XOR budget\n')
table(['Key','Tree',*map(str,M)],[[k,t,*[f"{r['optimal_batch'][str(n)]['variance']:.8f}" for n in M]] for k,D in trees.items() for t,r in D.items()])
p('### Per-edge and per-batch comparison at true budget 335\n')
table(['Input','Tree','Original batches','Optimal batches','Monotone lanes¹','Unrestricted lanes¹','Optimal batch widths'],[[k,t,*[f"{x:.7f}" for x in [r['unreordered']['335']['var'],r['optimal_batch']['335']['variance'],r['lane']['335']['var'],r['any']['335']['var']]],r['optimal_batch']['335']['widths']] for k,D in trees.items() for t,r in D.items() if t in ['native','hybrid','skew']])
p('¹ Lane curves use the legal reverse-peeling order in each spectrum file. The chemistry hybrid lane test uses the certified prefix order. The exact widths actually evaluated appear in each fits/*.json.\n')
p('## Snapping, refits and relaxation requirements\n')
p("""The unrelaxed test fixes the two-body angles after nearest-grid rounding. We solve ten cyclic FP64 block sweeps for W. Each block exactly solves a conditional rank-C positive-semidefinite approximation on the occupied Gram span with relative cutoff 10⁻¹¹ and orthogonal copy alignment. We refit native offsets with the density iteration, adjust an undershooting gap by offset bisection, and rotate the copy gauge. The adapted solve_one rotates near-degenerate eigenpairs, performs single/pair descent and two annealing passes, then alternates up to four constrained offset bends with rematching. The native moves kernel has group residue changes disabled. The λ_eff cutoff on offset bends is lifted so that failed large-error cases still get a refit. The canonical export convention is H2_I = o + Σ_b W. These finite alternating steps are local fits. No global optimum of the full joint problem is claimed.

Define the raw jump J = e₂(snapped and refitted) − e₂(source). The mixed/uniform ratio compares J on the same tree. To pass, training must retain at most (20 − e₂(source))/J of this jump. This is a necessary improvement at the measured baseline. An achieved training ratio is unidentifiable without a trained mixed checkpoint. No GPU or actual training was used.
""")
table(['Key','Tree','Grid','e₂ mHa','Jump mHa','J / uniform J','Allowed jump %'],[[*k.split('_',2),f"{chem[k]['e2_mHa']:.6f}",f"{d['jump_mHa']:.6f}",f"{d['unrelaxed_jump_ratio']:.6f}",f"{100*d['max_jump_fraction_retained']:.4f}"] for k,d in result['relaxation'].items()])
p('## All raw integer refits\n')
p('Key 11 denotes 11/127/37 and 15 denotes 15/95/29. The cons schedule is 777776666655555 and aggr is 777666555544444. The original_aggr rows preserve the file order. Other native and skew rows use legal reverse-peeling order. Hybrid rows use the certified order. Labels batch, lane and any give the exact transition budget. The full JSON retains the 75 widths, observed ranks, timing, hashes and raw metrics for each candidate.\n')
table(hdr,[metric(k,m) for k,m in chem.items()])
p('## Reproduction and limits\n')
p(f"""24/63/24, 24/63/22, 11/127/37 and 15/95/29 received full refits. 26/63/20 is an auxiliary spectrum and raw continuous control. The synthetic rows test the compiler cost model only. The results are empirical and include no uploader, cloud execution or GPU imports.

The Windows numerical worker peak was {rss['peak_single']:,} bytes and the compiler peak was {rss['compiler']:,} bytes. Their summed individual peaks bound overlapping heavy workers at {rss['conservative_overlapping_workers']:,} bytes. The workers used hard Windows working-set caps and single-threaded BLAS. The unmodified raw evaluator allocates larger virtual tensors and relies on OS paging. The cap applies to resident memory.

To reproduce from this lab with the named read-only dependencies, use Python 3.13 and the local MinGW toolchain. Put temporary files in this directory and disable bytecode. The scripts use only local Apache-2.0 sources and official read-only verification assets. Retain the accompanying notices.
""")
p(r'''~~~powershell
$env:TEMP = (Get-Location).Path
$env:TMP = $env:TEMP
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
g++ -O3 -std=c++17 -shared -static-libgcc -static-libstdc++ -o moves137.dll moves137.cpp
python -B spectrum.py
python -B hybrid.py
python -B prefix.py
python -B mixed.py
python -B more.py
python -B replay.py all
python -B compile137.py cons aggr water200
python -B summarize.py
python -B report.py
python -B chart.py
python -B hashes.py
~~~

Existing fits and verified circuit families are resumable. Use a fresh lab copy without generated folders to repeat every solve. results.json includes file-level provenance, complete curves, official pins and family replay records. SHA256SUMS.txt covers all files except itself.
''')
(W/'REPORT.md').write_text(''.join(lines),encoding='utf-8')
with open(W/'chemistry.csv','w',encoding='utf-8',newline='') as f:
    q=csv.writer(f)
    q.writerow(['case','shape','words','passed','e1_mHa','e2_mHa','E_gap','Lambda','lambda_eff','xor_budget','grid','sha256'])
    for k,m in raw.items():
        v=m.get('candidate')
        q.writerow([k,'/'.join(map(str,m['shape'])),m['words'],m['pass_chemistry'],*[m[x] for x in ('e1_mHa','e2_mHa','E_gap','Lambda','lambda_eff')],sum(v['transition']) if v else '',width(v) if v else '',m['sha256']])


