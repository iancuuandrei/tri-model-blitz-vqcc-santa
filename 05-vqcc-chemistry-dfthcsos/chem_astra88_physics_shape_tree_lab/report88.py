# SPDX-License-Identifier: Apache-2.0
"""Assemble the dossier and hash all completed local outputs."""
from pathlib import Path
import math,json,csv,hashlib,psutil,os,sys
os.chdir(Path(__file__).resolve().parent)
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def save(p,z):Path(p).write_text(json.dumps(z,indent=2,allow_nan=False)+'\n',encoding='utf8')
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def tab(h,rows):
    return '\n'.join(['| '+' | '.join(map(str,v))+' |' for v in [h,['---']*len(h),*rows]])
def f(v):return f'{float(v):.3f}'
def me(m):return [f(m['error_1']*1000),f(m['error_2']*1000),f"{m['lambda_eff']:.9f}"]
def main():
    checks=read('independent_checks.json')
    a=read('atlas.json');u=read('shape_checks.json');trees=read('tree_summary.json')
    head=read('headroom.json');scaled=read('copy_scaling.json')
    baseline=read('baseline.json')
    one=read('one6_validation.json');sub=read('subspace.json');wit=read('witness.json')
    shl={x.stem:read(x) for x in Path('.').glob('shl_*.json')}
    sig=checks['masks'];winners=read('winners.json')
    locks=list(csv.DictReader(open('tree_lock_showdown.csv')))
    bounds=list(csv.DictReader(open('prefix_bounds.csv')))
    process=[json.loads(line) for line in Path('resource_ledger.jsonl').read_text().splitlines()]
    assert all(p['peak_rss']<=350000000 and p['torch']==False and p['cuda_visible']=='' and p['omp']==p['blas']==p['mkl']=='1' for p in process)
    active=[]
    for p in process:
        try:
            t=psutil.Process(p['pid'])
            if abs(t.create_time()-p['start'])<30:active.append(p['pid'])
        except psutil.NoSuchProcess:pass
    assert not active and not list(Path('.').rglob('*.kmb'))
    # Sum per-process high-water marks for every overlapping interval.
    # This overcounts simultaneous RSS when peaks occur at different times.
    overlaps=[[p for p in process if p['start']<=s['start']<=p['start']+p['seconds']] for s in process]
    bound=max(sum(p['peak_rss'] for p in overlap) for overlap in overlaps)
    assert bound<=350000000 and max(map(len,overlaps))<=2
    resources=dict(peak_bytes=max(p['peak_rss'] for p in process),overlap_bound=bound,concurrent_workers=max(map(len,overlaps)),workers_left=active,build_samples=read('build.json')['peak_samples'],GPU_calls=0,WSL_calls=0,kmb=0,uploads=0)
    s6={c:shl[f'shl_{c}_6_sixbit'] for c in ('42','37')}
    save('brot6_audit.json',dict(universal_impossibility=False,fixed_h1=one,uniform_SHL=s6,subspace_bounds=sub['tables'],witness=wit,limits='Mixed precision isolates H1. The witness is outside the atlas. No global optimum or compact six-bit impossibility is claimed.'))
    stage={k:{'name':v,'sha256':sig[k]['hash'],'summaries':trees[v]} for k,v in [('stiffness',winners['stiff']),('lowquant',winners['low'])]}
    report=dict(method='CPU only, cold FCIDUMP, official chemistry metrics, no circuit verification',baseline=baseline,trees=stage,sign=sig,launch_order=['10/127/43','11/127/35','9/127/48'],atlas=checks['shape'],one_body=head['outputs'],sixbit=read('brot6_audit.json'),normalization=scaled,lower_bounds=checks['dual'],locks=checks['locks'],resources=resources,official_hashes=checks['official'])
    probes=read('probes88.json')
    assert len(probes)==7
    for z in probes:
        assert sha(z['archive'])==z['sha'] and abs(1000*z['metrics']['error_2']-z['refit'][-1][1])<1e-6
    report['shape_probes']=probes
    extended=read('extended36.json')
    assert sha(extended['archive'])==extended['sha']
    report['extended_36']=extended
    replay=[json.loads(line) for line in Path('raw_readback.jsonl').read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    source={'sixbit_witness.npz':wit['metrics'],'stiffness_42_4_16_12.npz':read('lock_tables/stiffness_42_4_16_12.json')['metrics']}
    source.update({v['archive']:v['metrics'] for v in scaled.values()})
    source.update({v['path']:v['metrics'] for v in head['outputs'].values()})
    assert len(replay)==6
    for rec in replay:
        p=Path(rec['path'])
        if not p.exists():p=Path('lock_tables')/p
        assert rec['sha']==sha(p)
        assert all(abs(float(v)-float(source[rec['path']][k]))<1e-10 for k,v in rec['metrics'].items())
    report['raw_readback']=replay
    save('RESULTS.json',report)
    bare=read('normalization_bounds.json')['bare']
    chart_names={'tree79':'#79','stiff3':'Concentrated','noise2':'Low rounding'}
    metrics=[]
    for c in ['42','37']:
        for k,title in chart_names.items():
            z=trees[k][c]
            variant={'tree79':'tree79','stiff3':'stiffness','noise2':'lowquant'}[k]
            d=shl[f'shl_{c}_7_{variant}']
            metrics.append([c,title,f"{z['share']:.2%}",f(z['peak']),f(z['tail']),f(z['last3']),f(z['raw']),f(d['locked_mHa']),f(d['official']['error_2']*1000)])
    locktable=[]
    for c in ['42','37']:
        for k in ['tree79','stiffness','terminal']:
            def entry(n,m,l):
                hit=next((x for x in locks if x['chart']==k and x['C']==c and (x['locks'],x['m'],x['L'])==(str(n),str(m),str(l))),None)
                return f(hit['e2_mHa']) if hit else '—'
            locktable.append([c,k,*[entry(*v) for v in [(1,22,6),(1,30,6),(2,16,12),(4,16,12),(4,22,6),(4,30,6),(8,16,12)]]])
    small=[]
    for c in ['42','37']:
        z=s6[c];m=one[c]['mixed_vector_metrics']
        small.append([c,f(1000*m['error_1']),f(1000*m['error_2']),f(z['raw']['error_2']*1000),f(z['locked_mHa']),f(1000*z['official']['error_2']),f(1000*z['official']['error_1']),f(sub['tables'][z['archive']]['bound_mHa'])])
    shapes=['11/127/42','11/127/37','11/127/36','11/127/35','10/127/43','10/126/43','10/128/43','9/127/45','9/127/48','12/111/36','12/112/36','11/111/39','11/111/37','14/95/31','16/95/27','16/96/27','15/95/29','20/79/21','20/80/21','24/63/18','24/64/18','28/63/15','28/63/24']
    shapetab=[]
    for key in shapes:
        v=u['named'].get(key,a['named'].get(key))
        shapetab.append([key+(' *' if v.get('outside') else ''),v['A'],v['RB2'],v['RC'],v['H16'],v['H32'],v['Q'],v['T_nl'],*[v[x] for x in ['ccx243730000','ccx220M','ccx200M','ccx190M']],f(v['psd_floor_mHa']),f(v['projected_SVD_upper_mHa']) if 'projected_SVD_upper_mHa' in v else '—'])
    normtable=[]
    for key,title in [('submission_base_11_127_42.npz','42 base'),('submission_base_11_127_37.npz','37 base'),('submission_11_127_37_f10_sweep10.npz','37 f10')]:
        v=scaled[key];x=checks['dual'][key]
        normtable.append([title,f"{baseline[key]['metrics']['lambda_eff']:.9f}",f"{x['gram']['lower']:.9f}",f"{x['weights']['lower']:.9f}",*me(v['metrics']),f"{v['drop']:.6f}",'['+title+']('+v['archive']+')'])
    schedule=read('schedule.json')
    focus=read('focused.json')
    upper=read('capacity.json')
    ranked=tab(['Shape','A','H16','Upper mHa','Max CCX/pass'],[['/'.join(map(str,z['shape'])),z['A'],z['H16'],f(z['upper']),z['ccx']] for z in u['frontier']])
    probe_table=tab(['Shape','Directions','SVD e₂','Refit e₁','Refit e₂','λ_eff','Archive'],[
        ['/'.join(map(str,z['shape'])),'frozen 7-bit' if z['frozen'] else 'continuous',f(z['SVD']),*me(z['metrics']),'[probe]('+z['archive']+')'] for z in probes])
    narrative=f"""# FeMoCo physics, shape and Givens-tree lab #88

**Keep the cold-start 7-bit route for compact loaders.** Both frozen one-body targets admit six-bit words below 20 mHa. A separate, uniformly six-bit construction passes full chemistry with 3,002 addresses. Its resource cost already exceeds 74 billion before loading. The compact six-bit dictionaries in this study miss chemistry even after lifting all copy and group restrictions on their weights.

**Changing the tree costs angle accuracy.** The concentrated tree cuts the largest follower stiffness by about 42%. It gives a worse two-body fit after the matched short CPU recovery. Exact reordering on the existing #78 topology preserves chemistry. The new topologies require fresh fitting. None of the {checks['locks']['locked']} frozen product-code projections passed. No circuit record, salt verification, GPU measurement or upload is claimed.

**Useful outputs.** The [37-copy table](scaled_submission_base_11_127_37.npz) and [42-copy table](scaled_submission_base_11_127_42.npz) reduce normalization by {scaled['submission_base_11_127_37.npz']['drop']:.5f} and {scaled['submission_base_11_127_42.npz']['drop']:.5f}. [The ten-follower variant](f10_onebody_retained.npz) preserves all 88,380 binary checks and improves one-body error modestly. [The unconstrained one-body variant](f10_onebody_unrestricted.npz) frees 8.47 mHa. Its old compression plan cannot be assumed.

## V8-OMEGA priorities

The following frontier is exact for a **specified screen**. Require a constructed continuous error ≤20 mHa using the four projected #78 families below. Minimize H16 and maximize the integer budget below 243.73M at λ_eff = 46.935. This leaves {len(u['frontier'])} distinct price points. The ordering for GPU work is a recommendation. Only fresh training and circuit construction can determine the winning shape.

{ranked}

1. **10/127/43** first. Its 85 banks and 3,090-CCX limit are a useful compromise. The supplied 14.29 mHa running fit would leave 13.99 mHa in quadrature. I did not inspect the live run. Compare matched hard-lock trials on the original tree and #79 before using the concentrated tree.
2. **11/127/35** as the cost experiment. Start from the clean 37-copy factorization and pass through 36 copies. The untrained 35-copy projection is 18.822 mHa. Recover continuous accuracy before spending a long integer run. The 36-copy bridge measures 15.430 mHa and permits 3,240 CCX.
3. **9/127/48** as the address-reduction experiment. It fits 77 banks and retains a 19.330 mHa continuous witness. Shrinking straight to 45 gives 26.664 mHa under this projection. No successful compact nine-group grid was established.

### Direct checks on the short list

I materialized the three frontier points and two additional shapes, applied 12 conditional PSD block sweeps and checked the resulting continuous factors with the official vector evaluator. These use exact one-body eigenvectors. Two further probes keep the #78 37-copy seven-bit two-body directions, reduce C, refit weights and rebuild one-body words. Those use the official integer evaluator. The SVD column is measured before the sweeps. These checks are independent of the four-family screen above. The new copy frame raises λ_eff substantially, so the 46.935 budget table cannot be applied to these probes as measured scores.

{probe_table}

Use the [probe receipts](probes88.json) to distinguish the continuous fit from hard locking. A continuous probe contains U, W and the stored identity offsets. The frozen variants also contain words and the actual tree.

The [extended 36-copy test](extended36.json) keeps all two-body angles fixed. After another 110 PSD sweeps, a copy rotation and fresh one-body quantization, the official result is {1000*extended['metrics']['error_1']:.6f}/{1000*extended['metrics']['error_2']:.6f} mHa at λ_eff = {extended['metrics']['lambda_eff']:.9f}. Its chemistry verdict is **{'PASS' if extended['metrics']['chemistry_pass'] else 'FAIL'}**.

The transferable threshold is the measured fit after locking. For comparison, the #78 corrected continuous values for A/B/C/D are 11.2764, 11.9056, 13.1889 and 12.5221 mHa. Their best short probes were 19.8643, 21.9555, 24.3809 and 21.1103 mHa. Only A and D have the two supplied deep bases here. The archived 14/95/31 and 11/111/37 controls reached 16.33 → 25.08 and 16.67 → 24.28 mHa. The supplied 28/63/24 pass is outside both limits. These historical figures provide context only.

## 1. Tree and scheduling experiments

[Batch comparison](comparison88.html) · [Per-edge sensitivities](edge_sensitivities.csv) · [Scalar derivatives](scalar_edge_sensitivity.csv) · [Finite differences](gradient_checks.csv) · [Stiffness tree](optimal_stiffness_tree.npy) · [Low-rounding tree](optimal_lowquant_tree.npy)

Rows are independently normalized. Use the symmetric isometric packing with off-diagonal weight √2, pᵢ = pack(uᵢuᵢᵀ), G block diagonal with blocks wwᵀ, R = PᵀGP − M and aᵢ = ΣⱼGᵢⱼpⱼ. For the split tangent v = ∂uᵢ/∂θ, A = ‖v‖² is the mass of its input branch. With d = pack(uᵢvᵀ + vuᵢᵀ), the derivative of the tensor is aᵢdᵀ + daᵢᵀ. Its exact squared Frobenius norm is

    H₂ᵢₖ = 4 ‖aᵢ‖² A + 2(aᵢᵀd)²
    H₁ᵢₖ = 2 λᵢ² A
    ∂‖R‖/∂θᵢₖ = 2 dᵀR aᵢ / ‖R‖

H₁ uses the ideal assigned eigenvalue on the one-body rows. S = √H is in Ha/rad. Batches sum H over independent row angles, in Ha²/rad². These are Jacobian norms, with the residual-dependent Hessian term excluded. Per-row arrays are stored under trees/ as S1 and S2. Across {checks['gradients']['count']} central differences, the largest tensor and scalar discrepancies were {checks['gradients']['max_tensor']:.3g} and {checks['gradients']['max_scalar']:.3g}.

All 75 split slots are eligible. The search compares a star, norm-ordered star, binary, balanced and weighted hierarchies, a tempered weighting for shallower trees, both native trees, #79 and protected candidates. Annealing swaps compatible subtrees, including leaves, at their scheduled slots. It searches both topology and batch membership. The five-bit signature pattern comes from #79. The concentrated search penalizes total and peak tail mass and rewards the first 15 splits. The nearest-grid search uses weighted squared sine error and reranks on the full physical tensor. The two selected files are best in this finite joint tournament. Global optimality is unproved.

{tab(['C','Tree','B0–2 share','Max tail','Σ tail','Σ B12–14','Raw e₂','Locked e₂','Refit e₂'],metrics)}

All error columns above are mHa on the same #78 corrected continuous inputs. The 14-wave CPU schedule freezes high curvature, grid-confident angles first. Between waves it minimizes a coupled tangent approximation with kernel (aaᵀ) ⊙ (uuᵀ), six inner L-BFGS iterations per wave. Then 15 block-coordinate PSD fits whiten the current projector Gram, retain the leading C positive eigenmodes and align the copy frame. Final offsets and one-body words are recomputed. The official angle evaluator checks both direct and final words. This short solver differs materially from #78’s full 320-wave nonlinear training. Its e₂ values cannot be compared as equal-budget improvements to the 17.304/18.968 mHa deep bases.

Individual longer searches reached {focus['42']['winner']['raw']:.3f} and {focus['37']['winner']['raw']:.3f} mHa on C = 42 and 37. Their extra errors after subtracting the continuous residual in quadrature were {math.sqrt(focus['42']['winner']['raw']**2-11.2764266813**2):.3f} and {math.sqrt(focus['37']['winner']['raw']**2-12.5220585795**2):.3f} mHa. #79’s historical 231.520 was an extra-error measurement on #74. No improvement over that figure was established.

### Sign proof and the cost of a new topology

For canonical signed bins −32 through 31, the top two bits match. Start the backward mask propagation at zero. At each split the child masks agree, so a change of gauge cannot negate a payload word. Merge by XOR with the unit vector for the current lane. At the root only a whole-row sign remains. Every path from root to leaf has the same lane XOR. Consequently all leaf depths must have the same parity. Both #78 base trees have depths 5, 6 and 7. A mere commuting reorder of either tree cannot give this certificate.

For each selected tree, all 75 edges and all 14 adjacent transitions satisfy the structural check. The replay covers all 32 masks on 1,473 physical rows plus 65 stress rows per tree. The largest signed component errors were {sig['stiffness']['max_vec_err']:.3g} and {sig['lowquant']['max_vec_err']:.3g}. Each mask also went through the full official evaluator. Algebraic invariance is exact. The largest absolute FP64 metric drift was {max(max(v['max_metric_drift'].values()) for v in sig.values()):.3g}. The two sign-test tables are re-encodings and fail chemistry. See [42-copy mask receipts](sign_stiffness_42.json) and [37-copy mask receipts](sign_lowquant_37.json).

The independent full-schedule permutation keeps each branch's split order. The largest signed component differences were {schedule['commute_42']['delta']:.3g} and {schedule['commute_37']['delta']:.3g}. Official e₂ remained 17.304366 and 18.967807 mHa. The 42-copy concentrated re-encoding instead measures 268.306263 mHa before any lock. The 37-copy value is 274.865169.

### Frozen locks and a conditional impossibility result

For n adjacent terminal deltas, keep the first 5(14−n) angles frozen. The remaining splits partition the orbitals into disjoint live branches. Every suffix preserves the squared amplitude inside each branch, and keeps any singleton amplitudes fixed. Project the symmetric-pair space onto the orthonormal normalized identities of those branches plus the off-diagonal pairs between singletons. Write B for this isometry. With fixed weights, BᵀRB is invariant under every suffix and its Frobenius norm lower-bounds e₂. Permuting complete rows together with their weights within a group preserves the same bound.

For four locks the concentrated tree alone forces at least 140.110 and 132.513 mHa for 42/37 copies. At eight locks the figures are 74.344 and 74.751. The #79 four-lock bounds are 133.797 and 135.473, falling to 74.774 and 73.165 at eight. The bounds exclude every suffix depth 1–12 on the concentrated tree, 1–11 on #79 with 42 copies, and 1–12 on #79 with 37 copies. Prefix edits, weight refits or joint retraining change the premises. See [all 120 restrictions](prefix_bounds.csv).

{tab(['C','Chart','1×22/6','1×30/6','2×16/12','4×16/12','4×22/6','4×30/6','8×16/12'],locktable)}

The table gives official e₂ in mHa. A dash means untested. The [showdown](tree_lock_showdown.csv) includes e₁, gaps, file hashes, edits and all controls. The sign-safe comparisons use source-order product-code projection with the same basis seed and one trial. The terminal experiments keep the original topology, group disjoint terminal splits by low paired cost, then use two within-group swap sweeps and three projection trials, with grid recovery for single 30/6. The M16 gauge is seeded with 6174. No weight or unrestricted prefix repair is applied to those projections. The #85 successes included extensive subsequent recovery. They remain historical controls.

Every projected transition was reconstructed from a bank intercept and its low and output factors over F₂. [Independent rank replay](lock_rank_checks.csv) confirmed the requested widths on all {checks['locks']['rank_checks']} transitions. Nominal prices 183, 149 and 173 CCX identify the three #85 code families. No new gate count is certified. The compact records under lock_tables/ carry the actual words, tree, order and P. Recover W by applying the stored order after subtracting 76 on the two-body rows, with the source offsets unchanged. The earlier #85 recovered controls were 19.6570/19.9926 mHa for two 16/12 locks and 17.0125/19.6947 mHa for one 22/6 lock on 42 copies.
"""
    rest(narrative,checks,a,u,head,scaled,one,sub,wit,small,shapetab,normtable,bare,resources)

def rest(narrative,checks,a,u,head,scaled,one,sub,wit,small,shapetab,normtable,bare,resources):
    doc=narrative+f"""
## 2. Six-bit feasibility and the scope of the bounds

The [six-bit audit](brot6_audit.json) separates three questions. The first pair of columns below is an isolated one-body experiment, using six-bit words for the first 76 rows with the two-body vectors decoded from the passing seven-bit inputs. The official vector evaluator therefore sees the original h′. The later columns are uniformly six-bit fits from continuous cold-start factors. Each fit builds its own new h′.

{tab(['Copies','Frozen h′ e₁','Control e₂','6-bit raw e₂','6-bit locked e₂','6-bit refit e₂','Refit e₁','Span floor e₂'],small)}

For each fixed h′, ten trees were annealed with eigenvalue-squared weights. The two best direct rounders entered conditional locking and coordinate sweeps. Deeper schedules reached 19.157559 mHa in [82 waves](deep6_42_0.npz) and 19.191428 mHa in [110 waves](deep6_37_1.npz). The integer step is π/32. Both trees pass the five-lane structural check. The maxima over 32 sign assignments are below 10⁻¹⁴. These are constructive upper bounds on the best one-body error, with no claimed global minimum. Re-encoding the entire frozen table at six bits on those same trees gives 563.702 and 581.821 mHa two-body errors. See [the distinct official evaluations](one6_validation.json).

For fixed decoded two-body directions, form Q by a thin QR of the packed projector columns. Every admissible two-body tensor has both ranges in span(Q). The distance to the larger unconstrained space of all QZQᵀ is √(‖M‖² − ‖QᵀMQ‖²). Even retaining extra orthogonal columns from a rank-deficient QR is conservative in exact arithmetic. The reported double-precision QR residual and orthogonality errors are below 6 × 10⁻¹⁴. This rules out weight-only rescue of the two measured dictionaries at numerical precision. Other directions remain possible.

For fixed J = 5, moving to six bits reduces the Givens charge from 1,950 to 1,650. Total non-loader T is {one['37']['resources']['5']['T_nl']:,} and {one['42']['resources']['5']['T_nl']:,} for 37/42 copies. Q is {one['37']['resources']['5']['Q']} and {one['42']['resources']['5']['Q']}. J = 6 has 13 loaders and Q of {one['37']['resources']['6']['Q']} and {one['42']['resources']['6']['Q']}. All sign certificates here concern J = 5.

### A uniform six-bit counterexample

[Witness table](sixbit_witness.npz) · [Official receipt](witness.json) · [Construction](witness88.py)

Use the 76 basis vectors and all 2,850 normalized pair sums. On any ordered binary split tree their nonzero branches require only θ = π/4 or π/2. The actual words are 0, 8 and 16. Their projectors span the real symmetric matrices. To represent X, give pair (i,j) coefficient 2Xᵢⱼ and subtract Xᵢⱼ from each corresponding diagonal coefficient, starting from Xᵢᵢ.

Use the leading 335 positive spectral factors of M. Regress the off-diagonal entries of H₀ onto those factors, with ridge 0.002. Scale the remaining off-diagonal matrix to Frobenius norm √0.002 and add it as one extra factor. Its offset cancels that remainder exactly. This adds at most 2 mHa to the two-body residual by the triangle inequality. The new h′ is diagonal, so the one-body rows are the coordinate basis.

The official angle-word evaluator on 1/2926/336 gives e₁ = {wit['metrics']['error_1']*1000:.4g} mHa, e₂ = {wit['metrics']['error_2']*1000:.6f} mHa, Λ = {wit['metrics']['Lambda']:.9f}, E_gap = {wit['metrics']['E_gap']:.9f} and λ_eff = {wit['metrics']['lambda_eff']:.9f}. All chemistry gates pass. With Q = 490 and T_nl = 67,276, even zero-cost loading gives {wit['score_without_any_loader']:,.2f}. This falsifies a universal six-bit prohibition. It leaves feasibility inside the compact atlas unanswered. A permanent F-CHEM-23 closure would overstate the evidence.

## 3. Exact resource and capacity atlas

[All shapes](shape_pareto_atlas.csv) · [Rank frontier](frontier.csv) · [Frontier including RB²](capacity_frontier.csv) · [Enumeration audit](shape_checks.json)

All {a['count']:,} positive integer shapes with 33 ≤ B ≤ 191, RB ≤ 1,724 and RC ≤ 512 are included. C can exceed B under the official factorization loader. SpinFreeData_V1 was called directly at N = 76, χ = 10, β = 7 and J = 5. H16 and H32 count nonempty banks including the reference bank. Mixed counts exclude bank zero. A = 1,473 therefore gives 93/47 total and 92/46 mixed. Q assumes a 128-qubit loader with exactly ⌈log₂ A⌉ selection bits. The no-ancilla column is the preparation-dominated lower end. The two Q conventions differ on {a['ancilla_sensitive']:,} small shapes.

For a strict target T, at λ_eff = 46.935, compute floor(((1000 T − 1) div (46935 Q) − T_nl)/2). Both neighboring integers were checked for each shape and each goal. The ideal columns use the optimistic 46.78617959252637 bound. No universal measured λ is presumed. Target headers below are in millions, each cell is the maximum integer CCX per pass. The last columns give a lower bound and a constructed upper bound on continuous e₂ in mHa.

{tab(['R/B/C','A','RB²','RC','H16','H32','Q','T_nl','243.73','220','200','190','Lower','Upper'],shapetab)}

The two starred shapes exceed A = 1,800. The 24-copy one also exceeds RC = 512. They are separate cost checks. At fixed copies the 111 → 112 jump adds 434 T on 12/36, 95 → 96 adds 434 T on 16/27, 79 → 80 adds 422 T on 20/21 and 63 → 64 adds 442 T plus three Q on 24/18. Exact QROAM and persistent register costs matter at the power-of-two boundaries.

The paired ERI matrix is 2,926 × 2,926, shifted using the verifier’s float32-rounded S. Its PSD rank-r lower bound includes the squares of all negative eigenvalues and omitted positive eigenvalues, with r = R min(B,C). The rank-289 floor is 20.187308 mHa. Rank 290 permits 19.858426 mHa. The negative tail alone costs 0.297650 mHa. A second bound unfolds one orbital and uses mode rank ≤ min(76,RB). Exactly {a['possible']:,} shapes survive both necessary tests. The rank-only Pareto comparison minimizes Q, T_nl and H16 while maximizing r. It leaves {a['pareto_possible']} rank-possible rows. Adding larger RB² as a separate objective leaves {checks['shape']['rb2_pareto']:,}. RB² is an empirical proxy.

For each shape, the constructive check projects the #78 A, B, C and D continuous factors onto retained orbital-projector spans in each group. It ranks atoms by the exact solo-deletion estimate, rotates copy axes by the local SVD, truncates copy and group prefixes and pads unused slots with zero coefficients. It evaluates ‖M‖² − 2 tr(YMYᵀ) + ‖YYᵀ‖² including cross-group terms. The lowest of the four feasible errors supplies the upper column. At the four original shapes the corresponding anchor errors agree with the source reports within 10⁻⁶ mHa. {checks['shape']['upper']:,} shapes have an explicitly constructed continuous e₂ ≤20 mHa. Large errors for smaller B show how poorly simple deletion transfers. They do not prove the shape fails after retraining. Neither bound certifies the discrete chemistry of a new shape.

## 4. One-body and normalization headroom

The official Hungarian assignment maximizes absolute overlap. With a unique assignment any signed row permutation just reindexes the same projectors and eigenvalues. On f10 the original, shuffled and sign-flipped tests all gave 19.723909 mHa. The permutation freedom becomes useful when the destination imposes a code. I priced all 76² source-destination combinations after the actual M8 gauge using the full signed-bin syndrome trellis, then solved the linear assignment. The additive surrogate fell from {head['identity_bill']:.8f} to {head['assignment_bill']:.8f}. That projected initialization ended at {head['trace_SHL'][-1]:.6f} mHa. Starting from the original locked words instead reached 19.663546 mHa while keeping 10 post-sign widths of 24. [Headroom receipt](headroom.json)

| f10 one-body experiment | e₁ mHa | e₂ mHa | Scope |
|---|---:|---:|---|
| Original | 19.723909 | 19.945673 | 10 checks per address |
| Prefix-only sweeps | 19.689236 | 19.945673 | First 15 angles writable |
| Full constrained recovery | 19.663546 | 19.945673 | 88,380 binary checks replayed |
| Free coordinate sweeps | 16.708582 | 19.945673 | No follower requirement |
| Fresh free one-body hard locks | 11.253890 | 19.945673 | Same tree and two-body rows |

### How far λ_eff can move

Let g₀ = E_upper − E_core + 113β₁ = −559.1324731485038, F = −g₀ and G = 3.914898. Let o be the native offsets, s the sums of each copy's weights and L the sums of their absolute values. H₀ is H1_THC − 113S/2 + β₁I. The rows of Y are the packed X factors. With h = H₀ − unpack(Yᵀo), g = E_gap and f = 2Λ − g,

    g = g₀ + 2 tr(h₋) + ½ ‖o‖²
    f = F + 2 tr(h₊) + ½ Σ ((L + |s + o|)² − o²)

Here h₊ and h₋ are the positive and negative parts, both PSD. Since L ≥ |s|, the last summand is nonnegative. The strict gap test gives λ_eff > √(GF) = {bare:.12f}. This is a lower bound. Attainment is unproved. A 0.15 reduction from any of the three controls is impossible.

A stronger fixed-Gram bound follows by taking 0 < t ≤ F/G and a symmetric certificate −2I ≤ Z ≤ (2/t)I. Then gf ≥ G[f+t(g−G)] and 2 tr(h₊)+2t tr(h₋) ≥ t tr(Zh). Dropping the nonnegative weight tax and minimizing the resulting quadratic over o gives

    λ_eff² ≥ G [ F + t (g₀ − G + tr(ZH₀) − ½ ‖Y pack(Z)‖²) ].

This depends on Y only through YᵀY. Retaining the tax and minimizing the two quadratic pieces on either side of o = −s gives the fixed-weight column. All six certificates were independently evaluated, including their eigenvalue limits. [Dual curves](dual_bounds.json) · [Certificate matrices](dual_certificates.npz)

{tab(['Input','Initial λ_eff','Gram floor','Weight floor','New e₁','New e₂','New λ_eff','Drop','Table'],normtable)}

All new rows in this table pass chemistry. The strongest observed reduction is {max(x['drop'] for x in scaled.values()):.6f}. The fixed-Gram certificates rule out 0.05 without changing the reconstructed tensor. The new fits explicitly change it. For each copy j scale its weights by √(1+dⱼ) and set its offset to zⱼ/√(1+dⱼ), so h remains H₀ − Yᵀz. The squared e₂ is exactly quadratic in d with kernel (YYᵀ) ⊙ (YYᵀ). The optimization uses regularized solves and a scalar Newton correction to restore the gap. It then rebuilds the one-body words. The resulting archives preserve the two-body angle rows. They require a new loader analysis. In particular the f10-derived scaled archive does not claim ten locks.

## Reproduction and limits

Run [run88.ps1](run88.ps1) from a fresh source-only directory at the same depth under sota_strike. Include the Python, C++ and PowerShell sources, notices and comparison HTML. Native Windows Python, NumPy, SciPy, psutil and g++ are required. The default script serializes the stages. Intermediate caches are reused in an existing run. The driver uses external read-only #78 solver code and cold checkpoints, the #79 tree and #85's CPU projection modules, verified against the supplied archive. [Input hashes](input_manifest.json) pin the checked FCIDUMP, fixed shifts, mathematical evaluator, costs, circuit contract and dependencies. No externally trained competitor arrays were used. The checker loads offsets as H2_I minus the sum of W and subtracts half the trace of S from H1_I.

The full official evaluator ran unchanged under an OS working-set cap. Peak measured worker RSS was {resources['peak_bytes']:,} bytes. The conservative sum of per-worker high-water marks for overlapping jobs was {resources['overlap_bound']:,} bytes. This is resident memory, distinct from virtual allocations. There were at most two single-lane numerical workers with OMP, MKL and OpenBLAS each set to one. Windows may create idle helper threads. [Resource ledger](resource_ledger.jsonl) records process lifetimes and high-water marks, including failed development attempts. The first control run used an incorrect offset conversion. Its receipts were replaced after matching verify.py and all three source metrics. A finite-difference check also caught a factor of two in the scalar-error derivative. The corrected derivative and tensor norms agree with all 30 probes.

The [final readback](raw_readback.jsonl) bypassed the local integral cache and recomputed six saved tables from the packaged FCIDUMP. All official metrics agreed within 10⁻¹⁰ in their native units. To recheck a single full integer table, run python -B replay88.py sixbit_witness.npz from this directory. The large raw reference caches can be rebuilt with python -B core88.py.

All lab workers exited. GPU use, WSL use, uploads and scratch KMB files were zero. The compact CSV and NPZ outputs are local research artifacts under the supplied Apache-2.0 terms and notices. No external program was killed. No sibling workspace was edited. Resource and chemistry results here do not establish full circuit admission or a new certified score.
"""
    Path('PHYSICS_SHAPE_TREE_DOSSIER.md').write_text(doc,encoding='utf8')
    names=sorted(p for p in Path('.').rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt')
    with open('SHA256SUMS.txt','w',encoding='utf8',newline='\n') as f0:
        for p in names:f0.write(sha(p)+'  '+p.as_posix()+'\n')
    print('dossier and manifests',len(names),resources,flush=True)
if __name__=='__main__':main()
