# SPDX-License-Identifier: Apache-2.0
"""Astra 98 additional measured comparisons for the final evidence note."""
def comparison(z):
    w=z['winner'];r=z['track2'];t=z['track1'];p=z['symbolic']
    new=[x for x in z['ranking'] if x['base']=='endgame']
    n=next(v for v in z['thresholds'] if v['score']==259000000)
    rows=['## Decision','']
    if new:
        best=new[0]
        old=next(x for x in z['ranking'] if x['base']=='anchor96')
        rows.append(f"The best fully replayed 227k candidate was {best['arm']} at {best['ccx']:,} CCX and {best['projected_score']:,.2f} projected. The best new recovery on the #96 grid was {old['arm']} at {old['ccx']:,} CCX and {old['projected_score']:,.2f}. The 227k result saved {old['projected_score']-best['projected_score']:,.2f} against that control. The unconstrained postfit e₂ fell by {t['baseline_postfit_mHa']-t['postfit']['e2_mHa']:.6f} mHa between the two grids. Both the optimization depth and the eventual constraints changed.")
        rows.append('')
    rows.append(f"At the selected normalization, sub-259M requires at most {n['max_ccx']:,} CCX. The measured difference from that limit is {p['ccx']-n['max_ccx']:+,} CCX. The nominal B2 and mixed B3 candidates each require 3,595 CCX before word-specific overhead. The H2 six-regular layout has seven ordinary batches including B0, giving 281 + 6 × 270 + 2 × 237 + 4 × 227 + 2 × 183 = 3,649 nominal CCX.")
    rows.extend(['','| Primary family | Best selected max(e₁, e₂) (mHa) | Run | Best compiled CCX |','|---|---:|---|---:|'])
    for family in ('H1','H2','H3','H4','H5'):
        group=[d for d in z['arms']+z['extensions'] if d['base']=='endgame' and d['design'].startswith(family)]
        if not group:continue
        best=min(group,key=lambda d:max(d['e1_mHa'],d['e2_mHa']))
        label=best.get('arm',best.get('extension'))
        costs=[d['ccx'] for d in group if 'ccx' in d]
        rows.append(f"| {family} | {max(best['e1_mHa'],best['e2_mHa']):.6f} | {label} | {min(costs) if costs else '—'} |")
    rows.extend(['','The family summary compares saved initial-run selections and continuation endpoints on the new grid. Error and CCX minima may come from different tables. Full cost evidence requires a passing table. For H5fit, B10 cost 218 CCX. The B6 and B8 m18 followers in H5pairfit also cost 218 each, one above the estimate.',''])
    return rows
def nine(r):
    if not r['opened']:return []
    last=r['probe'][-1]
    result='passed' if r['probe_e2_pass'] else 'missed'
    rows=['',f"The 320-wave grid {result} the two-body threshold by {abs(last['e2_mHa']-20):.9f} mHa. R9 therefore cleared the continuous gate, while this seven-bit probe {'satisfied' if r['probe_e2_pass'] else 'did not satisfy'} the grid test. The requested short campaign used SHL320 only. No longer R9 schedule or R9 loader score is inferred.",'','| Wave | Locked | Fit (mHa) | CPU e₂ (mHa) |','|---:|---:|---:|---:|']
    for d in r['probe']:rows.append(f"| {d['wave']} | {d['locked']:,} | {d['fit_mHa']:.9f} | {d['e2_mHa']:.9f} |")
    return rows

