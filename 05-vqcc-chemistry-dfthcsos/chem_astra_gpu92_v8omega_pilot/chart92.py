# SPDX-License-Identifier: Apache-2.0
"""Compact comparison of independent CPU measurements. No network resources."""
from report92 import *
def chart(d):
    import html
    allrows=d['best_by_setting']
    codes=[('omega',37,16,'#85 · 37 copies'),('omega',42,16,'#85 · 42 copies'),
        ('plant',37,8,'P_LSB · r8'),('local',37,80,'Local · 37 copies'),
        ('local',42,80,'Local · 42 copies'),('local',24,186,'Local · 28/63/24')]
    body=[]
    def fmt(z):return f'{z:.2f}'
    for kind,c,b,label in codes:
        pair=sorted([r for r in allrows if r['kind']==kind and r['c']==c and r['d_or_r_or_m']==b],key=lambda r:r['locks'])
        assert len(pair)==2
        val=[max(r['e1_mHa'],r['e2_mHa']) for r in pair]
        def x(v):return (v-17)/39*100
        cost=pair[0]['ccx'][0]
        if kind=='local':label+=' · d'+str(b)
        tip=' / '.join(f"{r['locks']} lock(s)  e₁ {r['e1_mHa']:.4f}, e₂ {r['e2_mHa']:.4f} mHa, λ {r['lambda_eff']:.7f}" for r in pair)
        body.append(f'''<div class="row" title="{html.escape(tip)}"><div class="key"><strong>{label}</strong><small>{cost} CCX per lock</small></div>
        <div class="track"><span class="bridge" style="left:{x(val[0])}%;width:{x(val[1])-x(val[0])}%"></span>
        <i class="marker a" style="left:{x(val[0])}%"></i><i class="marker b" style="left:{x(val[1])}%"></i></div>
        <strong class="fig {'pass' if pair[0]['passed'] else ''}">{fmt(val[0])}</strong>
        <strong class="fig">{fmt(val[1])}</strong></div>''')
    page='''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>FeMoCo terminal and adjacent errors</title><style>
* {box-sizing:border-box}
body {font-family:var(--font-sans,system-ui);color:var(--foreground,#242830);font-size:13px;margin:0}
main {padding:4px 0 2px}
h2 {font-size:17px;margin:0;line-height:1.35;letter-spacing:-.3px}
p {color:var(--muted-foreground,#666);font-size:12px;line-height:1.48;margin:5px 0 11px}
.row {display:grid;grid-template-columns: minmax(150px,1.05fr) minmax(125px,2fr) 59px 59px;align-items:center;gap:8px;min-height:54px;border-bottom:1px solid var(--border,#ddd)}
.key strong {font-weight:550;font-size:12px;display:block;line-height:1.32}
small {font-size:11px;color:var(--muted-foreground,#686868)}
.fig {font-size:13px;text-align:right;font-family:var(--font-mono,monospace);font-weight:500;letter-spacing:-.4px}
.track {position:relative;height:100%;background:linear-gradient(to right,color-mix(in srgb,var(--success,#168458) 9%,transparent) 7.692%,transparent 7.692%)}
.track:before {position:absolute;content:"";top:0;bottom:0;left:7.692%;border-left:1px dashed var(--success,#168458)}
.bridge {position:absolute;top:50%;height:2px;background:var(--border,#bbb)}
.marker {width:9px;height:9px;display:inline-block;vertical-align:middle}
.track .marker {position:absolute;top:50%;transform:translate(-50%,-50%)}
.a {background:var(--chart-1,#3776bd);border-radius:50%}
.b {background:var(--chart-2,#d27936);border-radius:1px}
.legend {min-height:26px;font-size:11px;color:var(--muted-foreground,#666)}
.legend .fig {font-size:11px}
.pass {color:var(--success,#168458);font-weight:700}
.axis {display:block;position:relative;line-height:1.4;height:20px}
.axis span {position:absolute;transform:translateX(-50%);white-space:nowrap;top:3px}
@media(max-width:540px){.row{grid-template-columns: 113px minmax(53px,1fr) 45px 45px;gap:4px;min-height:59px}.key strong{font-size:11px}.fig{font-size:12px}.legend{min-height:28px}.axis span:nth-child(2){display:none}.marker{width:7px;height:7px}small{font-size:10px}.legend .fig{font-size:10px}}
</style></head>
<body><main><h2>Three fits passed the terminal test</h2>
<p>Largest of e₁ and e₂ in mHa. The dashed line marks 20 mHa. Each row shows the best joint fit at each depth, including additional recovery.</p>
<div class="row legend"><span>Shape and code</span><div class="axis"><span class="pass" style="left:7.692%">20</span><span style="left:33.33%">30</span><span style="left:58.97%">40</span><span style="left:84.62%">50</span></div><div class="fig"><i class="marker a"></i> B14</div><div class="fig"><i class="marker b"></i> Pair</div></div>''' + ''.join(body)+'''
<p>Green values clear all chemistry gates. No fresh B13 + B14 pair passed. The archived #85 positive control is excluded.</p>
</main></body></html>'''
    (W/'comparison.html').write_text(page,encoding='utf8')
if __name__=='__main__':chart(read('RESULTS.json'))
