# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import math,json,hashlib
def read(n):
 return [json.loads(t) for t in Path(n+'.jsonl').read_text().splitlines()] if Path(n+'.jsonl').exists() else []
def digest(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def pair(z):
 return ('%.6f / %.6f'%(z['e1'],z['e2'])) if z else '—'
def shape(z):
 return '/'.join(map(str,z['shape']))
def m(d):
 return max(d['e1'],d['e2'])
res={n:read(n) for n in ['aliases','locks','base','banks','controls','stats','more','checks']}
res['preflight']=[dict(peak=255000576,source='core.py initial calibration process, Windows PeakWorkingSetSize',margin15=19.25647566384836,continuous24=13.47187461349946)]
peak=max(z['peak'] for name in res for z in res[name])
data=dict(SPDX_License_Identifier='Apache-2.0',verdict='No-go for the tested constructions. Local search only. No official score.',peak_RSS_bytes=peak,
 units='errors in mHa, gap in Ha, loader price in CCX per pass',**res)
aliases=sorted(res['aliases'],key=lambda t:(t['shape'],t['unique']))
locks={(t['shape'][0],t['k'],t['m']):t for t in res['locks']}
banks={(t['variant'],t['K']):t for t in res['banks']}
controls={(t['shape'][0],t['k'],t['m']):t for t in res['controls']}
stats=res['stats'][-1] if res['stats'] else {}
files=sorted([p for f in ('*.py','*.npz','*.dll','*.c') for p in Path('.').glob(f)])
data['sha256']={str(p):digest(p) for p in files}
Path('results.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
def rows():
 a=[]
 def add(t):a.append(t)
 add('<!-- SPDX-License-Identifier: Apache-2.0 -->\n# FeMoCo V9 #114 · structured loader feasibility')
 add('**KILL for these short CPU fits. No sub-200M seed.** Both error limits are 20 mHa. This is a fixed-shift chemistry screen with explicit integer words for the discrete experiments. No loader was synthesized, no grader run, no upload made. The numerical minima over a fixed projector span below are conditional. A better learned dictionary or a different binary code can change them.')
 if res['more']:add('With 1,184 distinct projectors, further orbital recovery gave '+', '.join('**%.6f mHa** at %s'%(x['grouped'],shape(x)) for x in res['more'])+'.')
 if banks:add('With all 15 L12 locks and full physical gradients, e₂ was 152.437329 mHa on 15/95/29 and 171.183871 mHa on the 24/63/24 control. The lowest e₂ across all seven-bit bank experiments was **%.6f mHa**. The all-15 L12 trials with mixed output rank 16 reached **%.6f mHa** at best.'%(min(z['e2'] for z in banks.values()),min(z['e2'] for z in list(locks.values())+list(controls.values()) if z['m']==16 and z['k']==15)))
 add('## The score arithmetic')
 add('For one pass P the score is λ_eff Q (T + 2P). At 24/63/24, 15 × 183 = 2,745, five gates over the supplied budget. This price needs λ_eff < %.9f. At 46.86 the score would be %.6fM. A lower bound near 46.78618 alone therefore does not rule it out.'%(2e8/390/10952,46.86*390*10952/1e6))
 add('The published #85 183 was a rank-16, L12 transition on 1,473 addresses. It was not an all-15 price on 1,588 addresses. At rank 30 the ordinary paired-write construction for 12 low functions already uses 180 writes before building low and high functions. #108’s 153 follower additionally needs low/output structure. Bank equality alone does not provide it. Cache synthesis, pure-high spill, one-body exception gates and cleanup still have to fit.')
 add('|Shape|Q|T outside loaders|P max at 46.86|P max at 46.95|Unrestricted rank-RC PSD error|\n|---|---:|---:|---:|---:|---:|')
 for z in stats.get('cost',[]):a[-1]+='\n|%s|%d|%d|%d|%d|%.6f|'%(shape(z),z['Q'],z['T'],z['pmax']['46.86'],z['pmax']['46.95'],z['PSDrank'])
 add('## 1 and 3 · Shared projectors from the first training step')
 add('K counts full two-body donor banks in this table. Empty high addresses are free. The first 76 rows straddle h=4. Recipients include its last four slots and the ragged last bank, unless a partial donor is specified. We chose slots within each rho, moved weights with their vectors and paired whole banks at the same low index across different groups. Every donor and its copies share an orbital variable throughout training. Recipient weights start at zero and can then diverge. Exact zero without a refit is reported only when C is unchanged. For 1,105 and 1,112 vectors the two partial boundary banks together contribute 1 or 8 additional unique rows beyond K=69. These are separate slot-count tests. They do not prove an affine-inclusive dimension of 69. The full-bank cases below use the explicitly measured number of distinct rows.')
 add('|Shape|K|Distinct|All PSD in span|Rank RC in span|Initial grouped refit|After joint training|\n|---|---:|---:|---:|---:|---:|---:|')
 for z in aliases:a[-1]+='\n|%s|%s|%d|%.6f|%.6f|%.6f|%.6f|'%(shape(z),str(z['K'])+(' + partial' if z['partial'] else ''),z['unique'],z['mixed_all'],z['mixed_rc'],z['conditional_init'],z['grouped'])
 add('For a fixed dictionary form the packed rank-one projectors P and an orthonormal row basis V. The best globally mixed PSD rank-s squared error is ||M||² − Σ max(λᵢ(VMVᵀ),0)² over the top s eigenvalues. Taking the full span or s=RC gives the two exact numerical relaxations above. They are lower bounds only while those orbital directions are fixed. The unrestricted PSD column in the cost table drops even this span constraint. None of these relaxations requires a seven-bit Givens chart.')
 add('For the grouped search, whiten each Pᵣ via Cholesky, subtract all other groups, and diagonalize the projected residual. Its largest C positive eigenpairs solve that block exactly. Eight Gauss–Seidel sweeps precede and follow nine preconditioned limited-memory quasi-Newton trials on tied orbitals and independent W. Each shared orbital receives its summed gradient. Full packed FP64 residuals determine acceptance. The 15-group run starts from #106 margin vectors. The 24-group runs start from #105. C=20 truncates the local covariances. R=28 adds four random frames at B=63, or uses held-out rows from the 24 groups at B=47. These are short local fits with unequal initialization quality. There is no global optimality claim.')
 for z in res['more']:add('Extended K=%d, %s. Two further cycles of 21 orbital trials plus ten conditional sweeps obtained %.6f grouped and %.6f / %.6f unrestricted / rank-RC in that new span.'%(z['K'],shape(z),z['grouped'],z['mixed_all'],z['mixed_rc']))
 add('## Exact GF(2) closure on 15/95/29')
 add('For H=94 impose H−K+1 disjoint bank pairs separated by XOR 16. The additional prefix variant uses XOR 96 instead, with X[h]=X[h XOR 96] XOR X[32] XOR X[64] for every h≥K. All three of these physical banks precede K, including at K=65. The identity holds including the 76 original rows. For all pairs the pointwise XOR is the same 16×75 mask. Equal differences give H−K independent linear equations. They preserve every affine high-address function, including the constant. Thus every transition lies in a shared subspace of dimension at most K, even after including the eight affine directions. The zero-mask case is exact aliasing. The nonzero case changes the low bit of column 73 everywhere and of column 74 at odd low addresses, in zero-based indexing. The joint case also enforces the three L12 checks. Every run restores the original first 76 words as explicit exceptions. The table shows ranks before exceptions, checked on the padded truth table. These are legal linear subspaces and do not assert that #108’s particular static high-product generator realizes them for the same cost.')
 add('|Family|K|Max bank + affine rank|Max output rank|Distinct two-body words|After W refit e₂|Final e₁ / e₂|\n|---|---:|---:|---:|---:|---:|---:|')
 for key,z in sorted(banks.items()):a[-1]+='\n|%s|%d|%d|%d|%d|%.6f|%s|'%(z['variant'],z['K'],max(z['affine_ranks']),max(z['output']),z['actual_words'],z['dc'][0],pair(z))
 add('All 15 batches use the same donor relation. Ten conditional PSD sweeps precede four discrete rounds, then eight more sweeps. The shifted models reopen the first 73 columns, preserving the shift. The joint case also reprojects the L12 checks. The K-only and K+L12 tables are separate from the rank-16 experiments. No untested compiler assumption can turn a failed chemical fit into a pass.')
 add('## 2 · Depth scaling for L12')
 add('Each cell is **e₁ / e₂ in mHa** measured on decoded seven-bit words. The #106 15/95/29 input reproduces '+pair(res['base'][0]['original'])+'. #105 24/63/24 is continuous, with e₂ 13.471875. Signed rounding on the #106 15-group tree plus two free recovery cycles yielded '+pair(res['base'][1]['unlocked'])+' before locking. Its high error confounds the direct 24-group curve. The supplemental #106 b2joint_3 control is a separate seven-bit continuation of the #105 24-group data with its own tree. It starts at '+pair(stats.get('control'))+'. A dash denotes an unrun control.')
 add('|Locked suffix|15/95/29 margin|24/63/24 direct|24/63/24 control|\n|---:|---:|---:|---:|')
 for k in range(2,16):a[-1]+='\n|%d|%s|%s|%s|'%(k,pair(locks.get((15,k,30))),pair(locks.get((24,k,30))),pair(controls.get((24,k,30))))
 add('### Rank-16 product code')
 add('|Depth|15/95/29 margin|24/63/24 direct|24/63/24 control|\n|---:|---:|---:|---:|')
 for k in [2,8,15]:a[-1]+='\n|%d|%s|%s|%s|'%(k,pair(locks.get((15,k,16))),pair(locks.get((24,k,16))),pair(controls.get((24,k,16))))
 add('At 15 locks we also recomputed the full molecular gradient on each of three fractional parity steps, before constrained integer updates. The 15-group L12-only run reached '+pair(controls.get((15,15,30)))+'. The 24-group controls at depth 15 above include this stronger relaxation. These trials start from the supplied checkpoint family. The structured optimizer acts from its first update. They do not duplicate an entire cold-start GPU trajectory.')
 add('Each depth has one shared permutation across all its locked nodes, restricted to the one-body sector and individual rho sectors. Positions with high curvature are first offered the four unconstrained low labels. Then 17,000 sector-local swap proposals are priced jointly. Signed six-bit bins use bit 6 equal to bit 5. Smooth cubic interpolation between adjacent bit signs gives a differentiable product-parity penalty. Five bounded steps use a local curvature model in the main sweep. For each of the disjoint low-address sets {0,1,8,9}, {2,3,10,11}, {4,5,12,13}, min-plus XOR convolution finds the exact best four-word repair for every possible syndrome under the quadratic price. A suffix of k<15 locks has k+1 nodes sharing one syndrome. At k=15 the zero incoming word forces zero syndrome. That extra condition may contribute to the jump at full depth. Incomplete checks containing a free tail word can always be completed.')
 add('The unrestricted output sweep typically has mixed rank 30. The additional rank-16 subcode permits 4,3,3,3,3 independent bits in the five lanes. A binary linear hash per lane fixes a separable row and node syndrome. This differs from #85’s optimized dense output basis. Integer training alternates exact conditional W fits with projected coordinate proposals from the full residual gradient. Each proposed batch is evaluated against the molecular objective, with backoff after an increase. Initial and final PSD sweeps number eight and six in the main curve. Four integer rounds are used. The supplemental molecular relaxation uses six integer rounds. Offsets start at −Yd, followed by up to five damped least-squares updates on the one-body error with recomputed eigensystem and Hungarian assignment. The search prioritizes e₂. It does not impose a gap retraction or a copy rotation to lower λ. The large e₁, gaps and normalizations are properties of these fits. None supplies a global lower bound.')
 add('## Reproduction and limits')
 if res['checks']:
  v=res['checks'][-1]
  add('All %d trained states were structurally rechecked. For %d selected states the official vector or projector kernels and an independent Gram identity reproduced e₁ within %.3g mHa and e₂ within %.3g mHa. This checks the cached molecular calculation without reparsing the raw FCIDUMP.'%(v['tables'],v['local_crosschecks'],v['diff_e1'],v['diff_e2']))
  add('A separate zero-weight control freezes every recipient weight at zero on the primary K=74 orbital dictionaries and solves ten conditional PSD sweeps on the remaining slots. It gives %.6f mHa at 15/95/29 and %.6f mHa at 24/63/24.'%(v['dummies']['a15_95_29_74_0'],v['dummies']['a24_63_24_74_0']))
  add('For the ordinary K=74 alias layouts, adjoining the free affine high-address functions to the 74 donor indicators yields dimension %d at 15/95 and %d at 24/63 under the tested padding. The first four one-body banks were extended with the label of h=4. This dimension counts a sufficient span, not a gate lower bound. The independent GF(2) experiments above explicitly avoid that overhead.'%(v['feature_ranks']['a15_95_29_74_0'],v['feature_ranks']['a24_63_24_74_0']))
 add('The FP64 array M is opened with read-only mmap and off-diagonal entries scaled by √2. Full residuals are accumulated in 192-row tiles. All stored errors use the fixed context and actual vectors or words, not the parity loss. Results include unsuccessful trials, per-iteration traces, input and artifact SHA-256 values and peak working sets. All .npz outputs here are diagnostic states, not submissions. Use a fresh copy of the scripts and C source in the same directory hierarchy if rerunning. The aliases and lock scripts skip finished cases.')
 add('Windows native CPU, one thread per BLAS/OpenMP library, CUDA device list empty. The numerical process has a hard working-set maximum of 255,000,000 bytes rounded to pages. Highest measured peak **%s bytes**. Processes ran serially. No other workload was changed.'%format(peak,','))
 add('~~~powershell\n$env:TMP=$PWD.Path\n$env:TEMP=$PWD.Path\n$env:CUDA_VISIBLE_DEVICES=""\n$env:OMP_NUM_THREADS="1"\n$env:OPENBLAS_NUM_THREADS="1"\n$env:MKL_NUM_THREADS="1"\ngcc -O3 -march=native -shared quad.c -o quad.dll\npython -B core.py\npython -B alias.py\npython -B run.py\npython -B banks.py\npython -B control.py\npython -B check.py\npython -B report.py\n~~~')
 return '\n\n'.join(a)+'\n'
Path('REPORT.md').write_text(rows(),encoding='utf-8')



if stats:
 chart={}
 for metric in ('e1','e2'):
  chart[metric]=[]
  for baseval,lookup,r in [(res['base'][0]['unlocked'],locks,15),(stats['control'],controls,24),(res['base'][1]['unlocked'],locks,24)]:
   series=[[0,baseval[metric]]]+[[k,lookup[(r,k,30)][metric]] for k in range(2,16) if (r,k,30) in lookup]
   chart[metric].append(series)
 chart['alias']=[[[v['K'],v[metric]] for v in aliases if v['shape']==shape0 and not v['partial']] for metric in ('grouped','mixed_all') for shape0 in [[15,95,29],[24,63,24]]]
 Path('curves.html').write_text(Path('chart_template.html').read_text(encoding='utf-8').replace('DATA114',json.dumps(chart)),encoding='utf-8')



