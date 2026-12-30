# SPDX-License-Identifier: Apache-2.0
"""Plot measured gate and physical-table errors from final receipts."""
from pathlib import Path
import json,html
D=Path(__file__).parent
def make(z):
    rows=z['stage1']['rows']
    def strip(xs,lo,hi,y,title):
        def project(x):return 130+(x-lo)*422/(hi-lo)
        out=[f'<text x="0" y="{y+4}" class="row">{html.escape(title)}</text>']
        out.append(f'<line x1="130" x2="552" y1="{y}" y2="{y}" stroke="var(--border)"/>')
        for rank,(x,color) in enumerate(xs):
            out.append(f'<circle cx="{project(x):.2f}" cy="{y-4.1+8.2*rank:.2f}" r="4.1" fill="var(--{color})"><title>{x:.5f} mHa</title></circle>')
        return ''.join(out)
    def axis(y,lo,hi):
        out=[]
        for v in range(lo,hi+1,5):
            pos=130+(v-lo)*422/(hi-lo)
            out.append(f'<text x="{pos}" y="{y}" text-anchor="middle" class="axis">{v}</text>')
        return ''.join(out)
    top=[]
    for i,r in enumerate([11,9,22]):
        a=[v for v in rows if v['shape'][0]==r];b=min((v for v in a if v['official']['lambda_eff']<=49),key=lambda v:v['e_c_mHa'])
        y=23+i*33
        top.append(strip([(a[0]['e_c_mHa'],'muted-foreground'),(b['e_c_mHa'],'chart-2')],10,35,y,'/'.join(map(str,b['shape']))))
        top.append(f'<text x="680" y="{y+4}" text-anchor="end" class="row">{b["e_c_mHa"]:.3f}</text>')
    bot=[]
    arms=[a for a in z['stage2'] if a['trials']]
    sel=[min(a['trials'],key=lambda t:max(t['e1'],t['e2'])) for a in arms]
    mx=max([30]+[int(max(t['e1'],t['e2'])//5+1)*5 for t in sel])
    for i,(a,t) in enumerate(zip(arms,sel)):
        y=22+i*33
        tag=a['tag'].split('_')[0]
        labels={'S1':'S1 · r8 free','S2':'S2 · r8','S3':'S3 · r6','S4':'S4 · graded','R0':'R0 · open','R3':'R3 · 3 links','R8':'R8 · 8 links'}
        bot.append(strip([(t['e1'],'chart-1'),(t['e2'],'chart-3')],0,mx,y,labels[tag]))
        bot.append(f'<text x="680" y="{y+4}" text-anchor="end" class="row">{t["e1"]:.2f} / {t["e2"]:.2f}</text>')
    def limit(pos,h):
        return f'<path d="M {pos} 5 V {h}" stroke="var(--destructive)" stroke-width="1.25" stroke-dasharray="3 3"/>'
    ht=44+33*len(arms)
    body='''<!doctype html><html lang="en"><meta charset="utf-8"><style>
    body{margin:0;color:var(--foreground);font:13px var(--font-sans)}
    h3{margin:0 0 6px;font-size:15px;font-weight:600}svg{width:100%;display:block}
    .row{font:13px var(--font-mono);fill:var(--foreground)}.axis{font:12px var(--font-mono);fill:var(--muted-foreground)}
    .key{display:flex;flex-wrap:wrap;gap:12px;font-size:12px;color:var(--muted-foreground)}
    .key b{margin-right:4px}p{color:var(--muted-foreground);font-size:12px;margin:6px 0}
    </style><body><h3>Continuous two-body error in mHa</h3>
    <div class="key"><span><b style="color:var(--muted-foreground)">●</b>β = 10⁻⁵</span><span><b style="color:var(--chart-2)">●</b>Lowest error with λ<sub>eff</sub> ≤ 49</span><span>Dashed line at 20 mHa</span></div>'''
    body+='<svg role="img" aria-label="Continuous error by shape" viewBox="0 0 690 126" style="height:126px">'+limit(130+10*422/25,102)+''.join(top)+axis(119,10,35)+'</svg>'
    if arms:
        body+='''<h3>Quantized table errors in mHa</h3>
        <div class="key"><span><b style="color:var(--chart-1)">●</b>One-body</span><span><b style="color:var(--chart-3)">●</b>Two-body</span><span>Values show one-body / two-body</span></div>'''
        body+=f'<svg role="img" aria-label="One- and two-body errors by arm" viewBox="0 0 690 {ht}" style="height:{ht}px">'+limit(130+20*422/mx,ht-24)+''.join(bot)+axis(ht-6,0,mx)+'</svg>'
        body+='<p>Each row uses the table with the smallest maximum error in that run. Both errors must be at most 20 mHa.</p>'
    (D/'comparison.html').write_text(body+'</body></html>',encoding='utf-8')
if __name__=='__main__':make(json.loads((D/'RESULTS.json').read_text()))
