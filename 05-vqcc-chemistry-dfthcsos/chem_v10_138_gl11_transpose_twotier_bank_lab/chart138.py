# SPDX-License-Identifier: Apache-2.0
from lab138 import *
data=json.loads(Path('results.json').read_text())
charts=[]
for r,x in data['analysis'].items():
    obs=[v[1] for v in x['bank_K']]
    bound=[v[1] for v in x['injective_K_floor']]
    s=['<section><b>'+'/'.join(str(i) for i in x['shape'])+'</b>']
    s.append('<div class="bars"><span class="limit"></span>')
    for i,(y,z) in enumerate(zip(obs,bound)):
        s.append(f'<div class="col" title="Batch {i} · {y} tested, floor {z}"><span class="bar" style="height:{100*y/128:.3f}%"><em>{y}</em><span class="floor" style="height:{100*z/y:.3f}%"></span></span><i>{i}</i></div>')
    s.append('</div></section>')
    charts+=s
html="""<!doctype html><html><meta charset="utf-8"><style>
*{box-sizing:border-box}body{margin:0;font:14px var(--font-sans);color:var(--foreground)}
h3{font-size:16px;margin:0 0 8px}p{font-size:12px;margin:0 0 18px;line-height:1.55}
section{margin:0 0 28px}section b{font-size:13px;font-weight:600}
.bars{position:relative;display:flex;gap:clamp(2px,1vw,8px);height:148px;margin-top:3px;border-bottom:1px solid var(--border);background:repeating-linear-gradient(to top,transparent 0,transparent calc(25% - 1px),var(--border) calc(25% - 1px),var(--border) 25%)}
.col{position:relative;flex:1;display:flex;align-items:end;justify-content:center}
.bar{background:var(--chart-2);position:relative;width:100%;border-radius:3px 3px 0 0}
.floor{position:absolute;background:var(--chart-1);bottom:0;left:0;right:0}
.limit{position:absolute;width:100%;bottom:23.4375%;border-top:2px dashed var(--foreground);z-index:2;pointer-events:none}
em,i{position:absolute;left:50%;transform:translateX(-50%);font:11px var(--font-mono)}em{top:-16px}i{bottom:-17px;color:var(--muted-foreground)}
legend{display:flex;gap:16px;flex-wrap:wrap;font-size:12px;margin:0 0 14px;padding:0}
mark{display:inline-block;width:10px;height:10px;background:var(--chart-2);margin-right:5px;border-radius:2px}
@media(max-width:450px){em,i{font-size:9px}legend{gap:7px}}
</style><body><h3>Banks needed for 98% of each batch’s stiffness</h3>
<p>Each batch can draw on 128 banks. The dashed line marks 30 banks. The lower bound allows each batch its own optimal permutation, keeping each group’s rows in distinct banks.</p>
<legend><span><mark></mark>Tested total</span><span><mark style="background:var(--chart-1)"></mark>Lower bound</span></legend>
"""+''.join(charts)+'<p>Batch index, 0–14</p></body></html>'
Path('comparison.html').write_text(html,encoding='utf8')
