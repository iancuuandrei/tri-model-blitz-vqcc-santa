# SPDX-License-Identifier: Apache-2.0
"""Responsive rank chart for the handoff."""
import json
from pathlib import Path
src=json.loads(Path('results.json').read_text(encoding='utf-8'))
series=[(key.replace('15_95_29_','').replace('_',' ').capitalize(),val['ranks']) for key,val in src['exports'].items() if 'margin' not in key]
series.sort(key=lambda x:sum(x[1]['M16']),reverse=True)
doc="""<!doctype html><html lang="en"><meta charset="utf-8"><style>
body{margin:0;color:var(--foreground);font:13px var(--font-sans,system-ui);font-variant-numeric:tabular-nums}figure{margin:0}figcaption{font-weight:600;letter-spacing:-.15px;margin-bottom:5px}
small{font-size:11.5px;color:var(--muted-foreground)}.grid{display:grid;grid-template-columns:104px 41px repeat(15,1fr);gap:3px;align-items:center;margin-top:12px}
.cell{font:500 11px var(--font-mono,monospace);height:25px;line-height:25px;text-align:center;border-radius:4px;background:color-mix(in srgb,var(--foreground) 5%,transparent)}
.dim{font-size:10px;text-align:center;color:var(--muted-foreground)}.name{font-weight:550;font-size:12px}.post{margin-top:10px}.block{display:contents}
@media(max-width:550px){.grid{grid-template-columns:31px repeat(15,1fr);gap:1px}.name{grid-column:1/-1;margin:7px 0 2px}.cell,.dim{font-size:9px}.dummy{display:none}}
</style><figure><figcaption>Independent transition bits by batch · 15/95/29</figcaption><small>Mixed GF(2) rank after removing functions of each address part</small>
<div class="grid" id="rank"><span class="dummy"></span><span></span></div>
<div class="post"><small>Each column is a five-word XOR transition. Both uncoded tables have rank 30. Color marks reductions. Circuit costs remain unmeasured.</small></div></figure>
<script>
const groups=DATA,el=document.getElementById('rank')
const label=(v,c)=>{let x=document.createElement('span');x.textContent=v;x.className=c;el.append(x);return x}
for(let j=0;j<15;j++)label(j,'dim')
groups.forEach(([name,r])=>{
 let key=label(name,'name')
 if(matchMedia('(min-width:551px)').matches)key.style.gridRow='span 2'
 for(let mode of ['M16','M8']){
 label(mode,'dim')
 r[mode].forEach((value,j)=>{
 let a=label(value,'cell');a.title=name+' · '+mode+' · B'+j+' · '+value
 if(value<30){a.style.background='color-mix(in srgb,var(--chart-1) '+(15+3*(30-value))+'%,transparent)';a.style.fontWeight=650}
 })
 }
})
</script></html>"""
Path('ranks.html').write_text(doc.replace('DATA',json.dumps(series)).replace('<html lang="en">','<html lang="en"><!-- SPDX-License-Identifier: Apache-2.0 -->'),encoding='utf-8')


