# SPDX-License-Identifier: Apache-2.0
from summarize import *
s=read('results')
r=s['unrestricted_mHa'];a=s['atlas'];raw=s['raw_replay'];one=s['single_group_cost']
def span(n,d=1920):return s['all_span_measurements'][n]['span_and_one_sided_mHa'][str(d)][0]
def costs(rows):
    out=['|R / B / C|A|T_nl|Q|Max <200M|Max <180M|Max <175M|Proxy/pass|Proxy M|',
         '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for z in rows:
        out.append('|{R} / {B} / {C}|{A}|{T_nl}|{Q}|{max200}|{max180}|{max175}|{pass_projected}|'.format(**z)+f"{z['score_projected']/1e6:.3f}|")
    return '\n'.join(out)
def grids():
    out=[]
    for i,d in enumerate(DS):
        out.append(f"|{d}|"+'|'.join(f"{r[n][i]:.4f}" for n in ('omp','joint','h850','h850_7','best'))+f"|{s['best_names'][i]}|")
    return '\n'.join(out)
def groups():
    out=[]
    for d,n in zip(DS[2:],s['best_names'][2:]):
        records=[z for z in s['group_fits'] if z['D']==d]
        z=next(z for z in records if z['source']==n and z['R']!=128)
        v=min(records,key=lambda a:a['psd_mHa'])
        out.append(f"|{d}|{z['R']} / {z['B']} / {z['C']}|{span(n,d):.4f}|{s['two_supergroup_bounds'][n]['two_supergroups_signed_floor_mHa']:.4f}|{z['psd_mHa']:.4f}|{v['psd_mHa']:.4f} ({v['source']})|")
    return '\n'.join(out)
def trees():
    return '\n'.join(f"|{k}|{s['trees'][k]:.7f}|{span('h1150' if k=='refined' else k):.5f}|" for k in ('star','comb','pivoted','exchange','balanced','refined'))
def law(n):
    f=s['empirical_laws'][n];v=f['all'];t=f['tail']
    return f"{v['a_mHa']:.4f} (D/1000)^−{v['b']:.5f} mHa, log R² {v['R2_log']:.5f}, largest relative discrepancy {v['max_percent_deviation']:.1f}%. Restricting to D ≥ 1,143 gives {t['a_mHa']:.4f} (D/1000)^−{t['b']:.5f} mHa"
txt=f"""<!-- SPDX-License-Identifier: Apache-2.0 -->
# Native six-bit FeMoCo search · #107

**HOLD. Neither gate fired.** At D = 1,920 a native six-bit tree achieved **19.43006879 mHa** unrestricted. That is 2.56993 mHa below the proposed KILL threshold and 5.43007 mHa above the GO threshold. No tested cost-compatible group assignment reached 25 mHa. There is no verified score.

A one-group PSD construction gives **{raw['e2_raw_mHa']:.8f} mHa** against the raw packaged integrals. Its shape is 1 / 1920 / 640. At J = 5 the official T_nl is {one['T_nl']:,} and Q is {one['Q']}. At assumed λ_eff = 47 even zero loader cost projects to {47*one['TnlQ']/1e6:.3f}M. This is a geometric witness only. The one-body table, offsets, SOS gap, normalization, circuits and official submission were outside this witness. The previous one-body observation on a different tree cannot be combined with it without retesting.

## Integral and witness checks

- [swap_psd.npz](swap_psd.npz) contains words2 (1920 × 75, integer 0…31), tree_edges (75 × 2), bits = 6 and w_b_rho_c (1 × 1920 × 640). SHA-256 `{s['unrestricted_PSD']['sha256']}`.
- [swap.npz](swap.npz) is the corresponding two-body word table. SHA-256 `{s['all_span_measurements']['swap']['sha256']}`. The best table has rank 1,920. Its largest absolute orthonormality defect was {s['all_span_measurements']['swap']['orthogonality']:.3g}.
- [witness.py](witness.py) projects the leading 640 positive eigenmodes scaled by their square roots via least squares. The resulting signed real factors give PSD covariance. After the packed residual passed 22 mHa, the official decoder and fixed-shift loader were used with an independent, low-memory raw pair replay. The packaged FCIDUMP passed the official hash check. All {raw['count']:,} two-electron records were reduced into symmetric pairs with float32 rounding and fixed shifts. Both the largest matrix discrepancy and decoder discrepancy were zero. Full residuals are streamed in blocks. This did not invoke the full submission verifier.
- Input M SHA-256 `{s['inputs']['M.npy']}`. Context SHA-256 `{s['inputs']['context.npz']}`. [Raw receipt](swap_psd_raw.json) and [input receipt](inputs.json).

## Exact resource scan and conditional projections

[atlas.csv](atlas.csv) covers all {a['count']:,} requested integer tuples. [pareto.csv](pareto.csv) contains {a['pareto']} nondominated rows when maximizing D and RC and minimizing the projected score. [atlas_brot6.py](atlas_brot6.py) calls unmodified SpinFreeData_V1 with N = 76, χ = 10, β = 6. Source SHA-256 `{a['model_sha256']}`. A = 76 + RB. T_nl includes both prep directions plus 1,650 Givens Toffolis. For every scanned point the verifier's prep temporary allocation covers any valid loader. Hence Q is the two persistent prep counts plus 6J plus the larger prep temporary count.

The claim that k₂ is always 4 needs a qualification. For B = 15 the inner Toffoli method caps it at 3. Its qubit method retains 4. Both are tabulated. No adjustment to the supplied model was made.

For target S and λ_eff = L, the maximum integer CCX/pass is ceil((S/(LQ) − T_nl)/2) − 1. Every strict boundary was checked on both sides at L = 47 and 48. Actual scored λ_eff depends on the submitted chemistry. The tables here assume **47**, J = 5 and r = 25. For the other J values the CSV provides both the fixed r = 25 sensitivity and natural r = 5J. At J = 4 a 25-bit payload is hypothetical.

The projected CCX per loader uses a 3+8 split, ceil(A/8) − 9 high products, 4 low products, ceil(7r/2) paired writes and a 3-gate allowance. Multiply by ceil(75/J) for a pass. Padding the last batch still unloads the preceding one. The unmodified model determines resources, while this loading formula is a scenario. For a check on scale, [calibrate.py](calibrate.py) counted static CCX opcodes in four external #103 r = 30 synthetic samples. At A = 1,501 and 1,588 the model gives 291 and 302 versus observed 283/299 and 295/338 for carrier/strict. No r = 25 circuits were synthesized. Of the 3,799 J = 5 rows, {a['by_J']['5']['200']} project below 200M and {a['by_J']['5']['175']} below 175M. Adding 36 CCX to each loader leaves {s['loader_stress_plus36_J5']['200']} and {s['loader_stress_plus36_J5']['175']} respectively. Active width is an upper bound after angle canonicalization, and savings are compiler-dependent.

### Five lowest projected scores at J = 5

{costs(a['strict_top5_J5'])}

### Lowest projections for five different B values

{costs(a['top5_by_B_J5'])}

### Requested chemistry examples and larger controls

{costs(a['examples'])}

## What the searches measured

All figures below are **full** packed Frobenius errors in mHa. The projected residual for a fixed dictionary is exact up to floating-point error. It is an upper bound on the best attainable span error across dictionaries. If F contains packed projector rows, Q = chol(FFᵀ)⁻¹ F has orthonormal rows. We compute sqrt(‖M‖² − ‖Q M Qᵀ‖²). A rank-deficient control repeated one direction across groups at 9 / 127 / 48, so two-pass orthogonalization retained its 1,142 independent directions. The truncated one-sided training loss in the logs is never substituted for this error.

|D|Single-mode OMP|Joint|850 core, 6 bit|850 core, 7 bit|Best 6 bit|Table|
|---:|---:|---:|---:|---:|---:|---|
{grids()}

The two 850-core controls share an exact axis/pair prefix. Both train their tails from scratch. Matched masked pursuit with a 1,150-row core and 16 sweeps gives **{span('tpm1150'):.5f}** at six bits versus **{span('trained7'):.5f}** at seven bits. The best curve uses separate optimization budgets. It need not describe a single nested dictionary.

The unweighted log-log regression for the best observed errors is {law('best')}. For single-mode OMP the corresponding estimate is {law('omp')}. Local exponents on the best curve are {', '.join(format(v,'.3f') for v in s['empirical_laws']['best']['local_b'])}. There is no exact universal scaling law implied by seven measurements, and no global minimum certificate.

### Four construction families and refinements

1. **Residual OMP.** [span6_solver.py](span6_solver.py) tracks a one-sided residual on 432 eigenvalue-weighted matrix modes. It selects the largest remaining mode norm, unpacks it, starts from the largest absolute eigenvector and sweeps all 64 choices per angle to maximize the absolute quadratic form. A second run applies two power steps. The projection is updated after each atom. The search over the entire discrete manifold is heuristic.
2. **Tree and joint pursuit.** For 240 leading matrix modes weight each orbital eigenvector by the squared product of mode and orbital eigenvalues. The top 3,072 terms cover {100*read('trees')['weight_fraction']:.3f}% of that weight. Quantize bottom-up, propagate signs to the parent and refine a shared tree by 240 label exchanges. [joint.py](joint.py) selects residual columns and alternates the orbital eigensolve with recombination of the 400 weighted modes. Every tree is rooted at 0. No seven-bit input dictionary is used to initialize the native searches.
3. **Exact coordinate subspace plus trainable tail.** The 76 axes and selected (eᵢ+eⱼ)/√2 give the coordinate span of the diagonals and selected pairs exactly. Start with the largest pair energies. In [pursuit.py](pursuit.py) remove that span, then fit each new projector by maximizing (uᵀHu)² / ((u²)ᵀB(u²)), where B marks pairs outside the exact span. The split probabilities change affinely in cos² and [masked.cpp](masked.cpp) evaluates all 64 options. This lets a nearly redundant projector express a useful direction after the core is removed. With 1,150 core vectors and 770 tail vectors the raw hybrid gave {span('h1150'):.4f}, masked pursuit {span('pm1150'):.4f}, 16 refits {span('tpm1150'):.4f}, another 42 refits {span('strong'):.4f}, and ten candidate replacement rounds {span('swap'):.4f}. [exchange.py](exchange.py) uses inverse-Gram leave-one-out gains followed by a joint least-squares acceptance check.
4. **Group-native controls.** [native_groups.py](native_groups.py) forms pivoted Cholesky modes of the positive spectral truncation, allocates co-localized fields and searches a separate native dictionary inside each group. Five projector refits precede the conditional PSD solves. Both this and direct grouping of the span-optimized dictionaries were tested. The latter is especially costly because the exact core and its correction vectors land in different groups.

Coordinate maximizers were checked on three ordinary and three masked objectives against all 75 × 64 single-word alternatives. Each final word fits five active bits via subtree sign propagation, which leaves the projector unchanged. Each physical register is still six bits.

### Shared trees on a matched 1,150-row core

|Tree|Weighted projector loss|Final span mHa|
|---|---:|---:|
{trees()}

The balanced tree won the matched raw hybrid test among the listed candidates. No test establishes optimality of the shared topology.

## Why the groups fail

|D|R / B / C|Best span|Signed lower bound¹|PSD fit on same table|Best grouped fit²|
|---:|---|---:|---:|---:|---:|
{groups()}

¹ [bound.py](bound.py) merges the first floor(R/2) groups into one and the rest into another, and permits arbitrary signed symmetric weights in both. Whiten both spans and rotate into principal-vector bases. Each coefficient pair then has Gram entries 1 on the diagonal and t = σᵢσⱼ off diagonal. The closed-form projection captures ‖H₂‖² plus Σ(H₁ᵢⱼ − tH₂ᵢⱼ)²/(1−t²). This yields a numerical lower bound for each tested grouping, even with unlimited copies. It does not cover regrouping or changing the tree.

² [groups.py](groups.py) whitens each group and projects the residual with that group removed onto its span. Keeping the largest C positive eigenpairs exactly minimizes that conditional block loss. The real factors may have either sign. Sweeps do not establish the joint optimum. Every fitted e₂ was independently recomputed from the explicit factors. Additional signed unconstrained conjugate-gradient diagnostics include normal residuals in [results.json](results.json) and are approximate. At D = 1,920 the 15 / 128 / 32 control is just outside the B grid. The in-grid 128 / 15 / 6 split on the best table gives {read('g128_15_6_swap')['psd_mHa']:.4f} mHa, with a two-supergroup signed floor of {read('lower_g128_15_6_swap')['two_supergroups_signed_floor_mHa']:.6f} mHa. The two cheapest J = 5 shapes 67 / 15 / 5 and 68 / 15 / 5 gave {read('g67_15_5_local67_15_5')['psd_mHa']:.4f} and {read('g68_15_5_local68_15_5')['psd_mHa']:.4f} mHa with group-native training. Their signed two-block floors are {read('lower_local67_15_5')['two_supergroups_signed_floor_mHa']:.4f} and {read('lower_local68_15_5')['two_supergroups_signed_floor_mHa']:.4f} mHa.

## Wave 3 decision

Keep six bits open as a representation result. Stop weight-only tuning on the measured groupings. The next experiment should use the same masked objective **within** groups, reserving exact axes and selected pair directions locally. Optimize assignment and dictionary together with the two-supergroup bound after each assignment change. Use 36 / 31 / 18 as a cost screen at 3,782 CCX/pass maximum for 200M under λ_eff = 47. Its present small-D error gives no reason to expect an immediate pass. Test 15 / 127 / 32 as a chemistry control only. Require a ≤14 mHa full span, a ≤25 mHa grouped CPU result and a compatible one-body solution on the same tree before escalation. A real submission still needs both errors ≤20 mHa, valid shift and normalization metrics, synthesized loaders and verifier replay.

## Reproduction and limits

Run [reproduce.ps1](reproduce.ps1) in this directory on the original Windows host with Python 3.13, NumPy {np.__version__}, SciPy, psutil and MinGW g++ 13.2. It uses NumPy's ILP64 OpenBLAS entry points. All training is CPU-only, single threaded. Each Python worker sets a Windows hard working-set maximum of 272 MiB. Largest measured Python peak working set **{s['peak_bytes']:,} bytes** ({s['peak_bytes']/1e6:.3f} decimal MB) from {s['peak_source']}. Source and output files stay in the lab. Only official metric/cost code and read-only input or calibration data are used externally. No GPU, WSL operations, guarded archive, uploads or submission certification.
"""
Path('REPORT.md').write_text(txt,encoding='utf-8')


