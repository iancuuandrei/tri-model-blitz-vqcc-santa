# SPDX-License-Identifier: Apache-2.0
"""Human-readable measured results from local receipts. No proxy loader prices."""
from pathlib import Path
import math,csv,json
def read(p):return json.loads(Path(p).read_text())
def csvrows(p):
    with open(p,encoding='utf8') as f:return list(csv.DictReader(f))
def mdtable(head,body):
    return '\n'.join(['| '+' | '.join(map(str,row))+' |' for row in [head,['---']*len(head),*body]])
def ha(x):return f'{float(x)*1000:.6f}'
def number(x):return f'{float(x):,.2f}' if x else '—'
def generate():
    rec=read('independent_recheck.json')
    board=read('results/overview.json')
    post=rec['post'];pre=rec['pre']
    names={'D':'11/127/37','B':'10/127/43','A':'11/127/42','Ds':'11/127/37 SHL320'}
    proof=read('submission_best_v7.emitted_ccx.json')
    best=read('submission_best_v7.official.json')
    assert best['archive_sha256']==proof['archive_sha256']==rec['sha256']
    trials=csvrows('trials.csv');proposals=csvrows('projections.csv')
    passed=sorted([row for row in trials if row['passed']=='True'],key=lambda r:float(r['model_score']))
    assert abs(float(passed[0]['model_score'])-rec['score'])<1.e-6
    target=243730000
    Q=rec['Q'];nl=rec['T_nl'];ccx=rec['ccx'];score=rec['score']
    budget=lambda v:math.ceil(.5*(v/(post['lambda_eff']*Q)-nl))-1
    bullets=[]
    def line(x):bullets.append(x)
    line('# FeMoCo V7-APEX • cold FCIDUMP experiments')
    line(f"""**Best verified model score is {score:,.2f} at {ccx:,} CCX per pass.** The 15 emitted loaders passed symbolic replay in both directions. The figure is {276907958.59-score:,.2f} below the supplied #77 record and {score-target:,.2f} above the supplied 243.73M comparator. The 260M, 243.73M and 220M targets remain unmet. There is no official salt certification for this run.

The [physical table](submission_best_v7.npz) contains the rewritten words and consistent orbitals. Use [the canonical copy](submission_best_v7.pre.npz) to repeat the rewrite. The [chemistry receipt](submission_best_v7.official.json), [ranks](submission_best_v7.widths.json), [exact parity maps and row order](submission_best_v7.constraints.json), [circuit receipts](submission_best_v7.emitted_ccx.json), [trace bundle](proof_best.zip), [independent recheck](independent_recheck.json) and [source](source.zip) refer to those same words.

The selected trial is `{best['source']}`. The physical archive SHA-256 is `{rec['sha256']}`.""")
    line(mdtable(['Frame','e₁ mHa','e₂ mHa','Λ','E_gap Ha','Domain','λ_eff'],[[a,ha(v['error_1']),ha(v['error_2']),f"{v['Lambda']:.10f}",f"{v['E_gap']:.12f}",v['gap_in_domain'],f"{v['lambda_eff']:.12f}"] for a,v in [('Before',pre),('After',post)]]))
    line(f"""The unmodified evaluator read both archives in fresh CPU-only interpreters. Both errors must be at most 20 mHa, Λ above 49, the gap in domain and above 3.914898 Ha, and λ_eff at most 46.935. The winner has {20-1000*post['error_1']:.6f} mHa of one-body margin and {20-1000*post['error_2']:.6f} mHa of two-body margin.

The official SpinFreeData_V1 model gives {Q} total logical qubits and {nl:,} non-loader Toffolis. The walk uses {nl+2*ccx:,} Toffolis. The score is λ_eff × Q × (T_nl + 2 × CCX per pass). At this exact normalization and shape the strict cutoffs require at most {budget(260000000):,}, {budget(target):,} and {budget(220000000):,} CCX per pass respectively. The comparisons use the numbers in the brief, without loading any competing table.""")
    line('## What the emitted circuits cost')
    line(mdtable(['Batch','m','L','Method','Low','High','Writes','CCX','HMR','Width'],[[t['k'],t['m'],t['L'],t['solver'],t['low'],t['high'],t['writes'],t['ccx'],t['hmr'],t['nq']] for t in proof['loaders']]))
    line(f"""All {rec['directions']:,} legal address-directions were replayed with the actual preceding and succeeding words. Replay checked selection, output, clean scratch and the coefficient of every measurement outcome. The pass uses {rec['HMR']:,} HMR operations and at most {rec['max_loader_qubits']} loader qubits. All {rec['mutations']} negative controls were rejected. The result is a constructive count for these operation streams. It does not establish optimality or file-format acceptance.""")
    line('## Cold-fit and tree comparison')
    rows=[]
    for name in ('D','B','A'):
        root=Path('runs')/name
        if not (root/'continuous/report.json').exists():continue
        src=read(root/'continuous/report.json')
        for q in read(root/'probe/report.json')['trials']:
            blocks=[read(f) for f in root.glob('lock*/report.json') if read(f).get('tree')==q['method']]
            foc=[read(f) for f in root.glob('focus*/report.json') if read(f).get('tree')==q['method']]
            passes=blocks[0]['passes'] if blocks else {}
            fmt=lambda v:'—' if v is None else f'{v:.6f}'
            rows.append([names[name],src['accepted'],fmt(src['e_c_mHa']),q['method'],q['safe_pairs'],fmt(q['e2_mHa']),fmt(passes.get('SHL320')),fmt(passes.get('relock2')),fmt(foc[0]['e2_mHa'] if foc else None)])
    line(mdtable(['Shape','Steps','Continuous','Tree','Safe pairs','64 waves','SHL320','Relock 2','Focused incl. pairs'],rows))
    raw=read('runs/D/continuous/rounding_phase5/report.json')
    line(f"""Errors above are two-body mHa before final one-body and gap recovery. Every shape used seed 42, its own pivoted Cholesky initialization, 600 projection steps and 7,600 positive-cone steps. Each tree screen started from its own shape's signed fit. The protected tree preserved all 75 payloads at all 32 sign assignments on 11/127/37, with maximum vector error {raw[1]['all32_max_vec_err']:.3g} up to row sign. The same final cold state rounded to {raw[1]['e2_mHa']:.6f} mHa on that tree and {raw[0]['e2_mHa']:.6f} on the native tree. The 64-wave ranking reversed. The lower-error refined tree was therefore also locked on 11/127/37. Its checks are imposed in the actual post-sign frame.

All five masks are the exact 93-bit constants from #77's release builder. Each control depends solely on address >> 4. Every paired half-bank mismatch count is zero. This also applies to the partial final bank on 10/127/43. The 3+8 emitter receives only a duplicated representation of these same masks. The 76 one-body addresses are included throughout.""")
    rows=[]
    for name in ('D','B','A'):
        for f in sorted((Path('runs')/name).glob('endgame*/report.json')):
            v=read(f)['best'];a=v['post_sign']
            rows.append([names[name],f.parent.name,ha(a['error_1']),ha(a['error_2']),f"{a['lambda_eff']:.8f}",'pass' if v['gate'] else 'miss'])
    line(mdtable(['Shape','Fit','e₁ mHa','e₂ mHa','λ_eff','Gate'],rows))
    line('## Depth and low modes')
    line('The 11/127/37 focused base missed the 18.5 mHa goal by 0.273781 mHa. On 11/127/42 the protected tree left only 0.074306 mHa of two-body margin. The focused continuation finished above 20 mHa, so the deep runs used the better two-pass grid. All intended mixed ranks were recovered in those runs. None passed chemistry. The final two-body readbacks were 313.430854 mHa for 12 followers at m = 18, L = 12, 459.245138 for 13 at m = 16, L = 12, 475.988163 for 12 at m = 14, L = 12 and 121.804306 for 12 at m = 18, L = 15. The extra 42-copy refined-tree control was screened at 64 waves only.')
    line('The best [11/127/37 archive](submission_11_127_37_best_v7.npz) is also the global winner. The best [11/127/42 archive](submission_11_127_42_best_v7.npz) costs 4,182 CCX per pass and 292,169,787.60 on the same model. No passing 10/127/43 archive was available.')
    line("""The strongest valid tables use L = 15. The lowest score came from six disjoint m = 20 followers. Each pair used an exact ten-word trellis and destination-specific sign prices. The m = 19 follow-up reached 19.814489 and 20.076410 mHa after two further cycles. It missed the two-body gate by 0.076410 mHa. The m = 22 run with eight followers passed after surface updates, whereas the nine-follower attempt missed. Eleven m = 24 followers passed on the focused 11/127/37 base. The smaller 10/127/43 shape did not meet the 19.5 mHa continuation gate.

For L = 6, the pilot fixed the first 20 physical words, chose complementary terminal rotations, learned a lane-wise full-rank binary fan and searched all 128 constant-plus-feature functions per active coordinate. It alternated whole-word changes, exact conditional weight sweeps, GPU relaxation of the remaining angles and a separate gap and offset fit. Neither single-transition pilot survived. No further L = 6 batches were added. The m = 22 last loader used 149 CCX with the five pure-high controls and 154 with them excluded. The whole-table costs in the diagnostic file carry no valid chemistry score.

For L = 12, the three quad sets were (0,1,8,9), (2,3,10,11) and (4,5,12,13). The tested systematic code shares low syndromes across nodes and solves for the remaining bits with a four-row XOR minimization. A within-group permutation carried the weight rows with it. These restrictions are stronger than the two rank bounds alone. The misses apply to this construction. The initial merge of the one-body rows broke the third check in the mixed bank at rows 68, 69, 76 and 77 for three runs. Repair changed only eligible one-body words and preserved the two-body objective. The corrected trials below have zero failed required quads. The original invalid proposals remain identified in the ledger.""")
    rows=[]
    for d in read('results/diagnostics.json'):
        a=d['post_sign']
        rows.append([d['stage'],d['nf'],d['m'],d['L'],ha(a['error_1']),ha(a['error_2']),f"{a['lambda_eff']:.6f}",d.get('last_ccx','—'),'pass' if d['gate'] else 'miss'])
    line(mdtable(['SHL base trial','Followers','m','L','e₁','e₂','λ_eff','Final loader CCX','Gate'],rows))
    line('The diagnostic table uses fixed-grid recovery on the GPU proposals. Independent one-body rematching and coupled recovery generated the passing alternatives in the full ledger. See [the structured circuit evidence](results/diagnostics.json) and [the projection ledger](projections.csv). A dash is unmeasured.')
    line('## Evidence and limits')
    line(f"""The input SHA-256 values were checked against the pinned official package. Only the raw FCIDUMP and fixed shifts supplied molecular data. The fixed #79 topology, the five #77 mask constants and the local solver and compiler source were reused. No third-party weights, warm tables, guarded archive, WSP input, WSL job, release binary, salt run or upload was used.

The GPU ran one job at a time. Peak sampled NVIDIA usage was {board['max_sample_MiB']} MiB. Peak reserved and allocated Torch memory were {board['max_reserved_MiB']:.1f} and {board['max_allocated_MiB']:.1f} MiB. Sampling cannot rule out a shorter driver transient. The largest recorded CPU helper working set was {board['peak_helper_rss']:,} bytes. CPU verification used an empty CUDA device list and single-thread BLAS. The initial six-disjoint-pair attempt stopped on a host allocation failure. Its logged partial result was excluded and the retry used disk-backed prices. The fast traceback matched the original test costs and words after using matching compiler optimization flags.

See [the GPU samples](devices.csv), [the final GPU reading](gpu_final.csv), [reproduction instructions](REPRODUCE.md), [the full archive ledger](trials.csv) and [hash manifest](SHA256SUMS.txt).""")
    line(f"## All {len(trials)} official-math readbacks, including {len(passed)} passes")
    line('Each row identifies a separate evaluation. Multiple weight fits can share a grid and a verified operation stream. Only rows satisfying the complete gate in both frames have a model score. The CSV includes raw Λ, gap, domain, both frames, per-loader ranks, hashes and proof paths. D and Ds denote 11/127/37, B denotes 10/127/43 and A denotes 11/127/42. The first uncorrected recoverq22, recoverq18 and recoverq16 rows failed the boundary check and were superseded.')
    line(mdtable(['Trial','e₁ mHa','e₂ mHa','λ_eff','Gate','CCX/pass','Model score'],[[r['trial'],f"{float(r['post_e1_mHa']):.6f}",f"{float(r['post_e2_mHa']):.6f}",f"{float(r['post_lambda_eff']):.8f}",'pass' if r['passed']=='True' else 'miss',r['ccx_pass'] or '—',number(r['model_score'])] for r in trials]))
    line('## All discrete projections')
    line('Two-body errors here are provisional. These states were never ranked using estimated loader costs.')
    line(mdtable(['Stage','Followers','m','L','Initial mHa','Retained mHa'],[[r['stage'],r['nf'],r['m'],r['L'],f"{float(r['initial']):.5f}" if r['initial'] else '—',f"{float(r['two_body']):.5f}"] for r in proposals]))
    Path('RESULTS.md').write_text('\n\n'.join(bullets)+'\n',encoding='utf8')
if __name__=='__main__':generate()



