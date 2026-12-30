# SPDX-License-Identifier: Apache-2.0
from common import *
def group(suffix):
 return {p.name[:-len(suffix)]:read(p) for p in sorted(Path('.').glob('*'+suffix))}
cert=group('.cert.json');base=group('.base.json');tc=group('.trackc.json')
routes=group('.route.json');bank=group('.bank.json');ms=group('.mask.json');probes=group('.loader.json')
best=read('best.json');b=cert[best['name']];o=b['official'];m=o['metrics'];score0=cert['167']['official']['score']
assert best['sha256']==g.sha256_file('best.zip') and o['score']==best['score']
with zipfile.ZipFile('best.zip') as z:
 assert len(z.namelist())==17 and z.testzip() is None
 npzsha=g.sha256_bytes(z.read('submission.npz'));assert npzsha==g.sha256_file(Path(best['name'])/'submission.npz')
 for k,r in enumerate(b['loaders']):assert g.sha256_bytes(z.read(f'angle_k_{k}.kmb'))==r['sha256']
for n,r in cert.items():
 a=r['official'];mm=a['metrics']
 assert a['status']=='PASS' and a['verified_shots']==len(load(n.rstrip('c') if n.endswith('c') else n)['angle_words'])*64
 assert a['resources']['angles_qubits']<=128 and len(r['loaders'])==15
 assert all(abs(mm[k]-r['raw'][k])<1e-10 for k in ('error_1','error_2'))
 assert mm['error_1']<=.02 and mm['error_2']<=.02 and mm['E_gap']>3.914898 and mm['gap_in_domain']
 for t in r['loaders']:
  assert t['verified'] and t['mutations_rejected']>=11 and t['qubits']<=128 and not any(t[j] for j in ('word_errors','phase_errors','selection_errors','scratch_errors','z_pow'))
for n,r in routes.items():
 r['family']=next((x for x in (n+'r',n) if x in cert),None)
 r['status']='VERIFIED' if r['family'] else 'RAW_PASS' if r['post']['pass'] else 'RAW_FAIL'
for n,r in cert.items():
 r['verdict']='GO' if n==best['name'] else 'REVISE' if n in names or n.startswith('167') or n.endswith('c') else 'KILL'
 r['status']='VERIFIED'
 ref=next((x for x in names if x in n),None)
 if ref:
  r['expected_loader_savings']=[orig['expected_one_way']-now['expected_one_way'] for orig,now in zip(cert[ref]['loaders'],r['loaders'])]
 r['expected_ccx']=sum(z['expected_one_way'] for z in r['loaders'])
bounds=read('jointbounds.json')
peaks=[json.loads(line) for line in Path('logs/peak.jsonl').read_text().splitlines()]
pk=max(x['peak_rss_bytes'] for x in peaks)
assert pk<=240000000
out=[]
def line(s=''):out.append(s)
def table(hdr,rows):
 line();line('| '+' | '.join(hdr)+' |');line('|'+'---|'*len(hdr))
 for row in rows:line('| '+' | '.join(str(t) for t in row)+' |')
 line()
line('<!-- SPDX-License-Identifier: Apache-2.0 -->')
line('# V10-TITAN 168 · FeMoCo76o113e · CPU')
line()
line(f"**GO · VERIFIED {o['score']:,.8f}**, improving the freshly replayed #167 score of {score0:,.8f} by **{score0-o['score']:,.8f}**. The gain comes from the fixed-word chemistry fit. The best feasible table remains at 3,590 CCX per pass. The 3,450 CCX target was missed.")
line()
line(f"Winner {best['name']} · 11/127/35 · 7-bit · e1 {m['error_1']*1000:.12f} mHa · e2 {m['error_2']*1000:.12f} mHa · Lambda {m['Lambda']:.12f} · gap {m['E_gap']:.14f} in domain · lambda_eff {m['lambda_eff']:.14f} · T {o['toffoli_count']} · total Q {o['num_qubits']} · largest angle loader {o['resources']['angles_qubits']} qubits.")
line()
line('The unmodified Windows verifier checked the extracted archive with 64 shots per address, 94,272 shots. Each loader also passed the symbolic and bidirectional checks with 11 or more rejected mutations, zero word, phase, scratch and selection errors, and zero Z_POW. The 128-qubit limit applies to ANGLE circuits. Total Q is the separate walk resource.')
line()
line('The 15 loaders are byte-identical to #167. They were extracted, individually proved, checked against the unchanged words and packaged again. No recompilation was needed for the fixed-word fit.')
line()
line('CCX by loader B0 through B14 = '+str([x['expected_one_way'] for x in b['loaders']]))
line()
line('best.zip SHA-256 = '+best['sha256'])
line()
line('submission.npz SHA-256 = '+npzsha)
line()
line('## Verification scope')
line()
line('VERIFIED means a fresh 64-shot unmodified dfthcsos.verify.verify family pass and matching raw replay. The raw replay uses SHA-checked packed FCIDUMP integrals and the official H1 routine. RAW_PASS and RAW_FAIL rows are chemistry screens. A standalone loader receipt measures only that transition. No score is assigned to an unverified family. Extrapolated walk scores are omitted.')
line()
line('The official verifier restores the fixed symmetry shifts. An exploratory beta adjustment in 167p therefore caused a discrepancy in the local replay. The exploratory change was discarded. replay_p.py recomputed the matching raw receipt using the official shifts. All retained official receipts agree with the separate replay to within 1e-10 Ha in both errors. The verifier file SHA-256 is '+g.sha256_file(g.VERIFIER_DIR/'dfthcsos/verify.py')+'.')
line()
line('## Verified families')
line()
line('The c suffix denotes fixed-word polish. The bank prefix denotes masked low-address factorization. BU denotes masked output parity with H1 free during refit. WBU also weights H1 by the local tangent norm. Counts are observed per pass and may differ from expected CCX for conditional gates. The JSON includes every expected and observed loader price, compiler name, SHA-256, error counts, and expected savings against the same starting base.')
def cr(n):
 a=cert[n]['official'];m=a['metrics']
 return (n,cert[n]['verdict'],f"{a['score']:,.6f}",f"{a['resources']['angles_toffoli_per_pass']:.6f}",f"{m['error_1']*1000:.8f}",f"{m['error_2']*1000:.8f}",f"{m['E_gap']:.9f}",f"{m['lambda_eff']:.9f}")
table(['Family','Verdict','Score','CCX','e1 mHa','e2 mHa','Gap','Effective lambda'],[cr(n) for n in sorted(cert,key=lambda x:cert[x]['official']['score'])])
line('The compiler search used the #166 hybrid and its cache89 backend with different bounded search budgets. These are measurements of the emitted families. Differences include compiler seed and search effects. No global optimum or causal gate saving is inferred from those differences.')
line()
# SPDX-License-Identifier: Apache-2.0
def criteria(r):
 metrics=r['official']['metrics']
 return (r['expected_ccx'],metrics['error_1'],metrics['error_2'],metrics['lambda_eff'])
def dominates(r,s):
 x=criteria(r);y=criteria(s)
 return all(u<=v for u,v in zip(x,y)) and any(u<v for u,v in zip(x,y))
front=[n for n in cert if not any(dominates(r,cert[n]) for r in cert.values())]
for n,r in cert.items():
 folder=Path(n[:-1] if n.endswith('c') else n)
 for k,t in enumerate(r['loaders']):
  assert g.sha256_file(folder/f'angle_k_{k}.kmb')==t['sha256'],(n,k)
 assert abs(r['expected_ccx']-r['official']['resources']['angles_toffoli_per_pass'])<0.05,n
line('### Observed Pareto frontier')
line()
line('A row is dominated when another verified family has no larger expected CCX, e1, e2 and effective lambda, with strict improvement in at least one. Expected CCX removes conditional-gate sampling noise. The official scores above use the measured counts. This frontier describes the tested families only.')
line()
line('Nondominated families = '+', '.join(sorted(front,key=lambda n:cert[n]['official']['score']))+'.')
line()
line('### Changes in expected CCX by loader')
line()
line('Positive values are savings against the original base for the same shape. Fixed-word fits use identical circuits. Where search budgets differ, these changes describe the two emitted files only.')
table(['Route','Total saved']+['B'+str(k) for k in range(15)],[(n,sum(r['expected_loader_savings']),*r['expected_loader_savings']) for n,r in cert.items() if n.startswith(('bank','BU','WBU'))])
line('The B0 search on the 15/95/29 bank refit required a second seed and a larger steering budget. Its successful receipt replaces the failed compilation attempt.')


line('## C · Fixed-word fitting and dead cells')
line()
line('For each group, w maps the copy vector C into H1 coefficients wC. The first fit projects updates perpendicular to C, preserving wC and the gap. It minimizes the exact H2 one-norm with a smoothed absolute value and an error penalty, then rotates copy space. 167L uses this projection. 167J, 167K and 167M use successive joint fits. The joint fit also varies wC. With trial y and unit vector c along C, set x = y + (1/s - 1) yccᵀ and C_new = sC. This preserves yC exactly. Choose s from the remaining gap after the H1 eigensolve. The gradient includes the gap retraction, the matched eigenvalue derivative and the packed two-body Gram objective. All final checks use the original fixed shift.')
line()
line('A row starts live at orbital zero. A zero sine kills the child and a zero cosine kills the parent branch. All unreachable angles were perturbed simultaneously in the invariance check. The residual below is floating-point roundoff.')
table(['Base','Dead','H1','H2','Max |ΔU|'.replace('|',''),'Polished lambda_eff'],[(n,base[n]['dead'],base[n]['dead1'],base[n]['dead']-base[n]['dead1'],f"{tc[n]['maxU']:.3g}",m['lambda_eff'] if n=='167' else tc[n]['post']['lambda_eff']) for n in names])
line('## A · Paired shifts and surgical prefix')
line()
line('KILL for the tested post-hoc multi-leader edits. A common XOR mask preserves every internal delta of the shifted island. The next leader sees the changed predecessor. The search processes leaders in order, alternates the high and low syndrome offsets, and solves each 30-bit weighted syndrome by min-plus dynamic programming. It preserves the carrier and assigns zero stiffness to dead cells. A k suffix counts checks, f2 exempts addresses 0 through 31. The 167 runs preserve the compressed H1 tail and refit the free prefix and offsets. The other bases use W fitting, softening, one_grid, constrained coordinate and pair moves, offset fitting and copy rotation. The mix rows retain a pure-low term. L12 rows also remove that term on the three omitted masks.')
line()
line('Measured surgical costs include the prefix. The m28 trial cost 301 CCX, 31 above the original. The m24 B13 test cost 272 CCX, two more than the original. The m22 version saved nine CCX at 261. Both failed chemistry. The zero-carrier m24 trial raced the hybrid backends. On 12/111/35 B14 at m24 with no prefix, global3slice with peel 0 returned no circuit at seeds 182, 166, 168 and 321. The priority66 fallback passed the loader check at 248 CCX. The table failed e1. Only successfully emitted candidates are listed in the JSON.')
table(['Route','B','fb','CCX','Q','Rejected mutations'],[(p['route'],p['batch'],p['fb'],p['receipt']['observed_mean_one_way'],p['receipt']['qubits'],p['receipt']['mutations_rejected']) for p in probes.values()])
line('## B · What the masks actually permit')
line()
line('For a rigid cell (h,l), write the 30-bit delta as u(h) XOR v(l) XOR U(h,l)V. XOR around a rigid bipartite cycle cancels both additive terms. Every resulting parity belongs to the row span of V. Gaussian elimination on the incidence equations produces a lower bound from the rank of the resulting cycle vectors. For simultaneous edits the test treats a cell as flexible whenever either endpoint can change. This only weakens the bound. The certificate concerns the specified splits, masks and output rank, without restricting other possible circuit designs.')
line()
line('With H1 live bits fixed, all 126 dense B6–B14 cases on the seven unstructured bases and all eight dense leader cases on #167 have rank lower bound 30 even at 38% free H2 bits. The two splits are counted separately. The same holds for all smaller tested masks. This explains why reducing individual bit-plane ranks frequently leaves the full mixed output rank unchanged. The proof does not cover regenerated H1 rows.')
line()
line('The bank solver alternates hard GF(2) systems for U and V, extending each with consistent soft equations in decreasing stiffness order. It works on full 16 or 8 address banks and leaves the partial bank untouched. Each accepted update checks every hard entry, propagates B6 through B14 and remeasures the compiler contraction. The second solver fits systematic rank-29 output factors and separable syndrome offsets. It tests 12 checks per batch and additionally relaxes H1 for BU. Schur weights rank proposals only. Neither search is exhaustive.')
table(['Free H2 %','4+7 planes reduced','3+8 planes reduced','4+7 BU feasible batches','3+8 BU feasible batches'],[(pct,*[sum(len(t['planes']) for r in bank.values() if r['pct']==pct and r['low']==L for t in r['stats']) for L in (16,8)],*[sum(int(t['possible']>0) for n,r in ms.items() if n.startswith('BU_') and r['pct']==pct and r['low']==L for t in r['stats']) for L in (16,8)]) for pct in [15,20,25,30,35,38]])
line('REVISE for masked rank reduction with fresh H1. On 12/111/33 the 25% bank fit saved two expected CCX, but the effective lambda increased enough to worsen the walk score. The passing BU 11/127/35 example reduced B13 to m29 but cost 281.5 versus 281 expected CCX on the base. The tested mixed tables did not improve the record.')
line()
line('## Coupled chemistry replay')
line()
line('Each row is a materialized refit. Mask enumeration, random syndrome starts and individual plane solves are search diagnostics. Only selected completions were refitted and only passing finalists were sent to family verification. Failed chemistry has no finite official score. A positive chemistry screen alone does not establish a beat.')
table(['Route','Replay','e1 mHa','e2 mHa','Gap','Effective lambda'],[(n,r['status'],r['post']['e1_mHa'],r['post']['e2_mHa'],r['post']['E_gap'],r['post']['lambda_eff']) for n,r in routes.items()])
line('## Reproduction and limits')
line()
line('Run Python with -B in this directory on Windows. guard166.py applies the working-set cap and single-thread environment before scientific imports and uses read-only Apache-2.0 libraries from the sibling research folders. common.py runs the census. cert.py 167 extracts and validates the original loaders. long.py, joint.py, joint2.py and joint3.py generate successive fixed-word candidates. Use release.py with the winning family name above for deterministic packaging and official replay. SHA256SUMS.txt includes the archive and all extracted files.')
line()
line('stiff.py generates weights. islands.py, mixed.py, l12.py and weighted.py handle the chemistry schedules. masked.py, freeh.py and banks.py run the factor searches. jointbounds.py reproduces the simultaneous cycle bounds. refine.py and bankfit.py refit selected tables. probe.py and lprobe.py emit individual loaders. The .cert.json files contain full receipts. results.json includes the mask sweeps, vector bases and refit records. No GPU, WSL or upload was used.')
line()
line(f'Windows hard working set = 220,000,000 bytes per worker. Maximum logged peak RSS = {pk:,} bytes. See logs/peak.jsonl for process-level records.')
Path('REPORT.md').write_text('\n'.join(out)+'\n',encoding='utf-8')
dump('results.json',dict(best=best,pareto=front,npz_sha256=npzsha,improvement=score0-o['score'],verified=cert,baseline=base,trackC=tc,refits=routes,standalone=probes,masked=ms,banks=bank,cycle_bounds=bounds,peak_bytes=pk,processes=peaks))
print(best,len(cert),len(routes),len(probes),pk)





