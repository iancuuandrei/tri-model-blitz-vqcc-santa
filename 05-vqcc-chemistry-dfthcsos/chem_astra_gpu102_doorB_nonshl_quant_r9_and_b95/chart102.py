# SPDX-License-Identifier: Apache-2.0
"""Compact stand-alone numerical comparison. No network resources."""
import json
from pathlib import Path
from html import escape
def chart(data):
    out=['''<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Seven-bit error and B95 checkpoints</title>
<style>
*{box-sizing:border-box}body{margin:0;color:var(--foreground,#20252a);font:13px var(--font-sans,system-ui);font-variant-numeric:tabular-nums}section{margin:0 0 16px}h3{margin:0 0 6px;font-size:15px;letter-spacing:-.02em}p{color:var(--muted-foreground,#737b85);margin:3px 0 9px;line-height:1.45;font-size:12px}
.row{display:grid;grid-template-columns:139px minmax(32px,1fr) 76px;align-items:center;gap:8px;min-height:26px}.axis{color:var(--muted-foreground,#737b85);font-size:11px}.track{position:relative;height:100%;display:flex;align-items:center}.num{text-align:right;font-family:var(--font-mono,monospace);font-size:12px}.point{position:absolute;height:10px;width:10px;border-radius:50%;transform:translateX(-50%);background:var(--chart-1,#3775bd)}.point.base{background:var(--muted-foreground,#81858b)}.point.best{background:var(--chart-2,#0e9282)}.track:before{content:'';position:absolute;inset:auto 0;height:1px;background:var(--border,#bbb)}.track:after{content:'';position:absolute;top:0;bottom:0;left:8.33%;border-left:1px dashed var(--success,#248b5d)}.ticks{display:flex;justify-content:space-between}.ticks span{position:relative}.chart{display:block;width:100%;height:148px;overflow:visible}.chart text{fill:currentColor;font:11px var(--font-sans,system-ui)}
@media(max-width:440px){.row{grid-template-columns:111px minmax(40px,1fr) 65px;gap:5px;font-size:11px}.num{font-size:11px}.ticks{font-size:10px}}
</style></head><body><main><section><h3>R9 two-body error · mHa</h3><p>Lower is better. The dashed line marks 20 mHa. Values above 42 are pinned to the right edge.</p>
<div class="row axis"><span>7-bit endpoint</span><div class="ticks"><span>18</span><span>24</span><span>30</span><span>36</span><span>42</span></div><span class="num">e₂</span></div>''']
    for name in ['SHL320','SHL_match','A_focus','B_ste','C_A','C_B','C_shlCPU','C_shl','D_admm','C_D']:
        if name not in data['endpoints']:continue
        row=data['endpoints'][name];v=row['e2_mHa']
        pos=max(0,min(100,100*(v-18)/24))
        mark='base' if name.startswith('SHL') else 'best' if name==data['winner'] else ''
        out.append(f'<div class="row" title="Tax {row["tax_mHa2"]:.3f} mHa²"><span>{escape(row["short"])}</span><div class="track"><i class="point {mark}" style="left:{pos:.4f}%"></i></div><span class="num">{v:.4f}</span></div>')
    out.append('</section>')
    tr=data['B95']['trajectory']
    if len(tr)>1:
        out.append('<section><h3>B95 continuous error · mHa</h3><p>Each point is a raw FCIDUMP replay. The 100k cutoffs are 12.10 and 12.30 mHa.</p>')
        out.append('<div style="position:relative;margin:0 24px 0 38px;height:176px"><svg class="chart" viewBox="0 0 500 148" preserveAspectRatio="none">')
        lo=min(11.9,min(x['e_c_mHa'] for x in tr)-.3)
        def xp(k):return (k-30000)*500/(tr[-1]['steps']-30000)
        def yp(v):return 12+120*(15-v)/(15-lo)
        for v in [12.10,12.30,13,14,15]:
            color='var(--success,#228c67)' if v==12.10 else 'var(--warning,#b38233)' if v==12.30 else 'var(--border,#ccc)'
            out.append(f'<path d="M0 {yp(v)}h500" stroke="{color}" vector-effect="non-scaling-stroke" stroke-dasharray="3,3"/>')
        pts=' '.join(f'{xp(x["steps"]):.2f},{yp(x["e_c_mHa"]):.2f}' for x in tr)
        out.append(f'<polyline points="{pts}" fill="none" stroke="var(--chart-1,#3775bd)" stroke-width="2" vector-effect="non-scaling-stroke"/></svg>')
        for x in tr:
            left=xp(x['steps'])/5;top=yp(x['e_c_mHa'])
            out.append(f'<i class="point" style="left:{left:.3f}%;top:{top-5:.2f}px"></i><span style="font-size:10px;position:absolute;left:{left:.3f}%;top:{top-21:.2f}px;transform:translateX(-50%)">{x["e_c_mHa"]:.2f}</span><span style="font-size:10px;position:absolute;left:{left:.3f}%;top:150px;transform:translateX(-50%)">{x["steps"]//1000}k</span>')
        for v in [12.10,13,14,15]:
            out.append(f'<span style="font-size:10px;position:absolute;right:calc(100% + 10px);top:{yp(v)-7:.2f}px">{v:g}</span>')
        out.append('</div></section>')
    out.append('</main></body></html>')
    Path(__file__).with_name('comparison.html').write_text(''.join(out),encoding='utf-8')
