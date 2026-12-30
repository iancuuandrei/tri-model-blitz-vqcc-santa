# SPDX-License-Identifier: Apache-2.0
from report import *
def make():
    d=prove()
    C=d['curves']; F=d['families']; T=d['telemetry']
    ab=d.get('rephased')
    m=[]
    add=m.append
    add('<!-- SPDX-License-Identifier: Apache-2.0 -->\n# FeMoCo #130 · Followers first, leaders last\n')
    add('**No qualifying table.** The reverse pair schedule retained four followers below 21 mHa on 15/95/29 and three on 24/63/24. Every forward chain crossed 21 mHa at B1. None reached seven followers at 17.5 mHa. Both additional complete controls failed raw chemistry. The supplied #129 benchmark of 259,195,847.33 remains unbeaten. No best.zip was created.\n')
    add('**CERTIFIED** · None in this run. **VERIFIED** · Raw vector and angle evaluations, frozen constraints and native loader recovery. **PROJECTED** · Arithmetic on chemistry-rejected tables only.\n')
    add('## VERIFIED · e₂ by follower count, mHa\n')
    add('| Run | R/B/C | Order | Rank / ANF | k0 | k1 | k2 | k3 | k4 | k5 |\n|---|---|---|---|---:|---:|---:|---:|---:|---:|')
    for key,curve in C.items():
        rank,l=next(iter(curve[1]['spec'].values()))
        shape='/'.join(map(str,d['raw']['checks'][curve[0]['name']]['shape']))
        typ='pairs' if key.startswith(('C5','C6')) else ('natural' if key.startswith('N') else 'low first')
        add(f'| {key} | {shape} | {typ} | r{rank} L{l} | '+' | '.join(f"{z['e_c']:.4f}" for z in curve)+' |'+' — |'*(6-len(curve)))
    add('\nForward k0 fixes B0. Pair k0 is fully continuous. Each subsequent pair fixes (13,14), (11,12), (9,10), (7,8), then (5,6). Each row ends at its first e₂ > 21. [Interactive pair curves](curves.html). Dashes and all later k through 13 are unmeasured. Partial e₁ is reported independently in [raw receipts](receipts/raw_waves.json). It already exceeds 20 at C5a and C5b k3.\n')
    add('The tree decoder requires parent-before-child order. Among legal splits we minimized the sum of square roots of the Schur stiffness. Against the same-budget natural-order controls N1/N4, this lowered the B0 error by 1.720 and 1.079 mHa respectively. At B1 the changes were +1.099 and −3.994 mHa. This deterministic comparison does not establish a general ordering advantage.\n')
    add('Each main follower used 32 full-table StageLM steps with 128 PCG iterations, 228 signed L-BFGS iterations and six conditional Cholesky-whitened PSD sweeps. The 7-bit prefix or suffix was immutable across waves, including the 76 one-body addresses. The GPU trellis optimized bank syndromes for three sampled bases at r16 and two at r12. It selected the lowest feasible price after top-48 quartet completion and, for L10, even-parity repair. The basis search is heuristic. Pair projection prices both words jointly. Endgame controls use the original angles, including representatives outside the canonical interval, and clip to the grid when locking. Their errors depend on that choice.\n')
    add('The largest numerical replay discrepancy over the 42 main and control checkpoints was %.3g mHa. The [data](results.json) include pre-relaxation errors, λ, free-angle counts, exact mixed ranks, mask checks and stage digests. The pre-relaxation residual uses the tilted target. The table uses the physical residual after the gap correction.\n'%max(abs(z['packed_delta_mHa']) for z in d['raw']['checks'].values()))
    if ab:
        add('### VERIFIED · Changing the angle representation\n')
        add('Some continuous angles moved outside the signed six-bit interval used by the seven-bit loader. R5a and R5b start at the identical first pair and re-express the remaining prefix in that interval before subsequent projections. The change preserves the current row projectors up to floating-point precision. [Separate raw receipts](receipts/raw_rephase.json) cover these trials.\n')
        for key in ['R5a','R5b']:
            rows=sorted((int(k.split('_k')[1]),z) for k,z in ab['checks'].items() if k.startswith(key))
            if rows:add(f"- {key} · k0–{rows[-1][0]} · "+', '.join("%.4f"%(z['official']['error_2']*1000) for k,z in rows)+' mHa')
        add('\nR5a k4 gave e₂ = 17.330 mHa with e₁ = 32.915 mHa. At k5 both changes of representation still exceeded the stopping limit. The largest observed sign-aligned coordinate change before projection was below 6 × 10⁻¹⁶.')
    add('\n## VERIFIED · Additional seven-bit controls\n')
    add('The deepest checkpoint under 17.5 mHa in each original 15/95/29 pair run had three followers. The later R5a representation check reached four but still missed the seven-follower trigger. We completed both as diagnostics, freezing B9–B14 throughout 92 scheduled progressive SHL stages, masked LM, W refitting and #126 H₂_I manifold snapping. The remaining nine batches were progressively locked over a single shared schedule.\n')
    add('| Control | e₁ before → after, mHa | e₂, mHa | Gap, Ha | λ_eff | CCX/pass | PROJECTED score |\n|---|---:|---:|---:|---:|---:|---:|')
    for k,z in F.items():
        row=z['raw']
        add(f"| [{k}](exports/{k}.npz) | {z['before']['e1_mHa']:.6f} → {row['e1_mHa']:.6f} | {row['e2_mHa']:.6f} | {row['E_gap']:.10f} | {row['lambda_eff']:.8f} | {z['ccx']:,} | {z['score_if_chemistry_passed']:,.2f} |")
    add('\n[Fresh FCIDUMP replay](receipts/raw_final.json) used unmodified dfthcsos math and verify.passes_accuracy. The two errors must each be ≤20 mHa and the gap ≥3.914912 Ha. The projected expression is λ_eff × 405 × (5751 + 2 × CCX). Neither row has a valid competition score. At the cheaper control’s λ, beating #129 requires ≤3,748 CCX/pass, a shortfall of 262. The strict limits for 244M, 230M, 215M and 200M are 3,359, 3,002, 2,618 and 2,235 CCX respectively.\n')
    add('### VERIFIED · Strict XOR loader costs in batch order\n')
    add('| Control | '+' | '.join(f'B{i}' for i in range(15))+' |\n|---|'+'---:|'*15)
    for k,z in F.items():
        add(f"| [{k}](compiled/{k}/audit.json) | "+' | '.join(map(str,z['ccx_by_batch']))+' |')
    add('\nFor each loader we selected the cheapest verified candidate. The search compared #124 and #125 block-triangular shears on all transitions, adding #112, its sheared version and #121 on dense transitions. No claim of global optimality. Independent symbolic checks and unmodified Windows recovery covered 1,501 addresses × 64 shots in each direction per loader (four seeds × 16). Q ≤128. Zero word, phase, selection, scratch and Z_POW errors. Per family, 135 symbolic rejections and 15 additional simulator mutation rejections. [C5a faults](receipts/mutations_C5a_k3.json) · [C5b faults](receipts/mutations_C5b_k3.json). [compiled_best](compiled_best/README.md) contains the lower projected diagnostic.\n')
    add('## Provenance and limits\n')
    add(f"RTX 5050 Laptop · peak allocated {T['max_allocated_mib']:.2f} MiB · peak reserved {T['max_reserved_mib']:.2f} MiB · maximum recorded working set {T['max_observed_rss_bytes']:,} bytes. Allocator cap 2,200 MiB. Native Windows only. No uploads. [Commands and input paths](REPRODUCE.md) · [all SHA-256 digests](SHA256SUMS.txt).\n")
    add('[A100 driver](job_04_followers_first_a100.py) was smoke-tested on the RTX 5050, including both pair ranks and forward L10. No hosted A100 run. The local 24/63/22 smoke input is a truncation of #111 and the 26/63/20 input is from the #113 kit. Production runs should use the job_02 checkpoints.\n')
    add('| Input | SHA-256 |\n|---|---|')
    for name,val in [('FCIDUMP',d['raw']['pins']['FCIDUMP']),*d['inputs'].items()]:
        add(f'| {name} | `{val}` |')
    Path('RESULTS.md').write_text('\n'.join(m)+'\n',encoding='utf8')
if __name__=='__main__':make()
