# SPDX-License-Identifier: Apache-2.0
"""Attach the separately budgeted recovery results to the matched table."""
from pathlib import Path
import csv,html
from report82 import table,build,get
def publish():
    f='single_follower_pareto.csv';base=table(f);extra=table('single_recovery.csv')
    fields=['id','e1_mHa','e2_mHa','delta_e2_mHa','lambda_eff','Lambda','E_gap','chemistry_pass','angle14_ccx',
        'saved_ccx_per_mHa','receipt','sha256','trace','trace_sha256']
    for r in base:
        z=[p for p in extra if p['m']==r['m'] and p['L']==r['L']]
        best=min(z,key=lambda p:(p['chemistry_pass']!='True',float(p['e2_mHa']))) if z else None
        for k in fields:r['recovery_'+k]=best[k] if best else ''
        r['matched_nondominated']=not any(float(p['e2_mHa'])<=float(r['e2_mHa']) and int(p['angle14_ccx'])<=int(r['angle14_ccx']) and p is not r for p in base)
    with open(f,'w',encoding='utf8',newline='') as h:
        w=csv.DictWriter(h,fieldnames=base[0]);w.writeheader();w.writerows(base)
    build()
    r=Path('L6_L12_FEASIBILITY.md');s=r.read_text(encoding='utf8')
    s=s.replace('The best verified passing pass in this experiment uses','The lowest projected score among the passing tables came from')
    s=s.replace('They are inequalities, not additional measured circuits.','Only the 11/127/42 circuits were emitted in this study.')
    s=s.replace('The cost of dropping output compression is small relative to the L6 chemistry loss.','Dropping output compression recovers little of the L6 error.')
    s=s.replace('## What stronger recovery changes','The CSV keeps the primary measurements intact and links separately budgeted attempts in the recovery columns. Blank cells mean the extra search was not run.\n\n## What stronger recovery changes')
    s=s.replace('The permutation column refers to the initialization','The extra 16-bit W optimization stopped early at iteration 57. The [183-CCX table](tables/limit16.npz) is a feasible local result. Its [trace](results/limit16_angle.json) is bound to the exact post-sign words. The permutation column refers to the initialization')
    s=s.replace('## GPU recommendation','**Best return per mHa.** The paired (24,12) single lock saved 40 CCX for 0.8580 mHa, or 46.62 CCX/mHa. The most compressed passing (16,12) trial saved 93 for 2.1173 mHa, or 43.92 CCX/mHa. Extra recovery budgets differed.\n\n## GPU recommendation')
    r.write_text(s,encoding='utf8')
    chart=['<!DOCTYPE html><html><head><meta charset="utf-8"><style>body{margin:0;color:var(--foreground,#242d37);font:13px var(--font-sans,system-ui)}.top,.row{display:grid;grid-template-columns:52px 1fr 54px 60px;gap:8px;align-items:center;font-variant-numeric:tabular-nums}.row{height:28px}.top{font-size:11px;color:var(--muted-foreground,#81858b);padding-bottom:6px}.top span:nth-last-child(-n+2),.row span:nth-last-child(-n+2){text-align:right}.bar{position:relative;height:9px;background:var(--secondary,#e7ebee);border-radius:3px}.bar:after{content:"";position:absolute;left:25%;width:1px;top:-9px;bottom:-9px;background:var(--muted-foreground,#80848b)}i{display:block;height:100%;border-radius:3px}p{margin:10px 0 0;font-size:12px;color:var(--muted-foreground,#757b81)}</style></head><body><div class="top"><span>m, L</span><span>e₂ after recovery · mHa</span><span>e₂</span><span>CCX</span></div>']
    for nm in ['try24','try22','j24_12','j22_12','end18','limit16','j30_6','j22_6']:
        t=get(extra,nm);e=float(t['e2_mHa']);c='var(--success,#279278)' if t['chemistry_pass']=='True' else 'var(--warning,#ca7f34)'
        chart.append(f'<div class="row"><span>{t["m"]}, {t["L"]}</span><div class="bar"><i style="width:{(e-17)/12*100:.3f}%;background:{c}"></i></div><span>{e:.3f}</span><span>{t["angle14_ccx"]}</span></div>')
    chart.append('<p>Bars span 17–29 mHa. The line marks 20 mHa. The six passing rows and two L6 misses use separate recovery budgets.</p></body></html>')
    Path('frontier.html').write_text(''.join(chart),encoding='utf8')
if __name__=='__main__':publish()
