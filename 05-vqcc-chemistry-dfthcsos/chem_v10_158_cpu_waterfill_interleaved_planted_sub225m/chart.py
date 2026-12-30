# SPDX-License-Identifier: Apache-2.0
from summary import *
z=read('waterfill_analysis.json')
data={}
for key in NAMES:
    a=z[key+'_continuous']['layouts']['P11']['fixed_I']
    data[key.replace('_','/')]=[a['bound']['relaxed_dp'],a['best']['ratio'],a['schur'],a['profiles']['ratio'],a['extreme']['ratio']]
html="""<!doctype html><html lang="en"><meta charset="utf-8"><style>
body{font-family:var(--font-sans);font-variant-numeric:tabular-nums;margin:0;color:var(--foreground)}
header{display:flex;align-items:center;justify-content:space-between;gap:6px;flex-wrap:wrap;font-size:14px}
nav{display:flex;gap:4px}button{background:transparent;color:inherit;border:1px solid var(--border);border-radius:8px;font-size:12px;padding:5px 7px;cursor:pointer}
button[aria-pressed=true]{background:var(--secondary);border-color:var(--muted-foreground)}
p{font-size:12px;color:var(--muted-foreground);line-height:1.45;margin:6px 0}
#bar{margin:16px 0 6px}
.row{display:grid;grid-template-columns:147px 1fr 54px;gap:10px;align-items:center;height:30px;font-size:13px}
.row .rail{background:var(--secondary);height:12px;border-radius:3px}
.row .fill{height:100%;border-radius:3px}
.row b{text-align:right;font-size:13px}
@media(max-width:480px){.row{grid-template-columns:120px 1fr 47px;gap:6px;font-size:12px}}
</style><body><header><strong>Relaxed P11 · fixed B/B7</strong><nav></nav></header>
<p>Lower is better. Each bar starts at zero on the same linear scale.</p>
<div id="bar"></div>
<p id="foot"></p>
<script>const d=DATA;const labels=['Optimistic floor','Best integer DP','Uniform Schur','Best listed profile','Extreme profile'];
function show(k){
document.querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',String(b.textContent===k)));
const [floor,best,base]=d[k];document.querySelector('#bar').innerHTML=d[k].map((v,i)=>'<div class="row"><span>'+labels[i]+'</span><div class="rail"><div class="fill" style="width:'+v/90*100+'%;background:var(--'+['muted-foreground','chart-2','chart-1','chart-3','chart-4'][i]+')"></div></div><b>'+v.toFixed(3)+'</b></div>').join('');
document.querySelector('#foot').textContent='Removing precedence and batch quotas leaves at most a '+(base/floor).toFixed(3)+'× gain over uniform Schur ordering. The target was 1.3×. These are model ratios, not chemistry errors.'}
for(let k of Object.keys(d)){let b=document.createElement('button');b.textContent=k;b.onclick=()=>show(k);document.querySelector('nav').append(b)}show('11/127/35')</script></body></html>"""
Path('comparison.html').write_text(html.replace('DATA',json.dumps(data)),encoding='utf-8')

