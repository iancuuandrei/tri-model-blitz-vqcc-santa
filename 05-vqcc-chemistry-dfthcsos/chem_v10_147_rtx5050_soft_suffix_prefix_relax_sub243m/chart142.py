# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import json
from html import escape
x=json.loads(Path('results.json').read_text())
ref=x['comparison']
data=[('Public target',ref['public'],'--muted-foreground'),('#134',ref['134'],'--chart-2')]
for s,v in sorted(x['verified'].items(),key=lambda z:z[1]['score']):
    data.append(('/'.join(map(str,x['raw'][s]['shape'])),v['score'],'--chart-1'))
page="""<!doctype html><html lang="en"><head><meta charset="utf-8"><style>
* { box-sizing:border-box }
body{margin:0;color:var(--foreground);font:13px var(--font-sans)}
header{display:flex;justify-content:space-between;align-items:baseline;margin:3px 0 14px}
small,.axis{color:var(--muted-foreground);font-size:11px}
.row{display:grid;grid-template-columns:94px minmax(100px,1fr) 76px;column-gap:13px;align-items:center;height:36px}
.plot{height:36px;position:relative;background:linear-gradient(to right,var(--border) 1px,transparent 1px) left center/33.333% 100%;border-right:1px solid var(--border)}
.rule{height:2px;position:absolute;top:17px;background:var(--tone);left:0;opacity:.65}
.dot{width:10px;height:10px;position:absolute;top:13px;transform:translateX(-50%);background:var(--tone);border-radius:100%}
.value{font-size:13px;text-align:right;font-variant-numeric:tabular-nums;font-weight:600}
.axis{display:flex;justify-content:space-between;margin:0 -10px}
@media(max-width:425px){.row{grid-template-columns:79px minmax(80px,1fr) 65px;column-gap:10px}.value,body{font-size:12px}}
</style></head><body><header><strong>Walk score in millions</strong><small>Lower is better</small></header>"""
for name,v,color in data:
    f=(v/1e6-240)*100/30
    page+=f'<div class="row"><span>{escape(name)}</span><div class="plot" style="--tone:var({color},var(--foreground))"><div class="rule" style="width:{f}%"></div><div class="dot" style="left:{f}%"></div></div><div class="value">{v/1e6:.3f}</div></div>'
page+='<div class="row"><span></span><div class="axis"><span>240</span><span>250</span><span>260</span><span>270</span></div></div></body></html>'
Path('scores.html').write_text(page,encoding='utf-8')

