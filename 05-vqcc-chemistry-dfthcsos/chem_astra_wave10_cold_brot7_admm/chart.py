# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import json,csv
rows={r['name']:r for r in csv.DictReader(open('work/results.csv',encoding='utf-8'))}
def panel(name,note,items):
    return [name,note,[[title,*[float(rows[k][f]) for f in ('e1_mHa','e2_mHa','lambda_eff')]] for title,k in items]]
panels=[
    panel('Copy counts','B = 127. The first four fits use the same integer directions. The remaining rows show how changes in the weight fit affect accuracy and normalization at C = 48.',[(f'C = {k}',f'fin{k}-joint') for k in (45,46,47,48)]+[('Lowest e₂','clean160-best'),('λ ≈ 47.65','norm0-joint'),('λ ≈ 47.23','norm1-joint'),('Near λ 46.9','norm2-joint')]),
    panel('Methods','R = 9, B = 127, C = 48. All errors include the fitted one-body words and identity offsets.',[('ADMM','a1-joint'),('Weighted ADMM','a2-joint'),('Periodic','s1-joint'),('Periodic + beam','sc-joint'),('Adaptive tree','d1-joint'),('Localized','long1-joint'),('Amplitude fit','i1-joint'),('Lowest e₂','clean160-best')]),
    panel('Width','The two wider controls clear both chemistry gates at C = 52. Only B = 127 is in scope. The 170-direction and first 127-direction results use continuous relaxation between grid fits.',[('B = 200','b1-joint'),('B = 170','reheat170-joint'),('B = 127, pruned','reheat127-joint'),('B = 127, direct','clean160-best')])]
html="""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Seven-bit FeMoCo chemistry</title><style>
:root{color-scheme:light dark;--txt:var(--foreground,CanvasText);--muted-text:color-mix(in srgb,var(--txt) 70%,transparent);--line:color-mix(in srgb,var(--txt) 16%,transparent);--bar:var(--chart-1,#348797);--end:var(--chart-4,#d98241)}
*{box-sizing:border-box}body{margin:0;color:var(--txt);font:13px/1.45 var(--font-sans,system-ui)}button{font:inherit;color:inherit;background:transparent;cursor:pointer;border:none;padding:6px 10px;border-bottom:2px solid transparent;white-space:nowrap}button[aria-pressed=true]{border-color:var(--txt);font-weight:600}button:hover{background:var(--secondary,#80808018)}nav{display:flex;gap:4px;border-bottom:1px solid var(--line);margin:0 0 15px}.entry,.col{display:grid;grid-template-columns:125px minmax(100px,1fr) 63px 63px 65px;align-items:center;column-gap:9px}.entry{height:39px;border-bottom:1px solid var(--line)}.entry b{font-weight:520}.entry span,.col span{text-align:right;font-variant-numeric:tabular-nums}.col{font-size:12px;color:var(--muted-text);height:22px}.graph{position:relative;display:flex;align-items:stretch;height:10px;border-radius:2px;background:color-mix(in srgb,var(--txt) 5%,transparent)}.graph:after,.scale:after{content:'';position:absolute;left:var(--gate);height:39px;top:-15px;border-left:1.5px dashed var(--txt)}.seg{background:var(--bar);border-radius:2px 0 0 2px}.tail{background:var(--end);border-radius:0 2px 2px 0}.scale{position:relative;height:100%}.scale div{position:absolute;left:var(--gate);transform:translateX(-50%);white-space:nowrap;top:-1px;color:var(--txt)}.scale:after{top:16px;height:7px}.key{display:flex;flex-wrap:wrap;gap:6px 15px;font-size:12px;margin:12px 0;color:var(--muted-text)}.key i{display:inline-block;width:10px;height:9px;margin-right:6px;border-radius:2px}.note{font-size:12px;color:var(--muted-text);min-height:38px;max-width:670px}#chart{min-height:334px}.v{font-weight:650}.intro{font-size:13px;margin:0 0 7px;font-weight:600}
@media(max-width:520px){.entry,.col{grid-template-columns:92px minmax(56px,1fr) 47px 47px 42px;column-gap:4px;font-size:11px}.entry b{line-height:1.15}.key{font-size:11px}.note{min-height:69px}button{padding:5px 6px;font-size:12px}nav{gap:1px}.scale div{font-size:10px}}
</style></head><body>
<nav aria-label="Comparison"></nav><div class="intro">Two-body error in mHa</div>
<section id="chart" aria-live="polite"></section>
<div class="key"><div><i class="seg"></i>Up to 20 mHa</div><div><i class="tail"></i>Excess over 20 mHa</div></div>
<div class="note"></div>
<script>const data=DATA;
function draw(k){
const [label,note,rows]=data[k], max=k===1?48:32, gate=2000/max;
document.querySelectorAll('button').forEach((el,i)=>el.setAttribute('aria-pressed',String(i===k)));
let chart=document.querySelector('#chart');chart.style.setProperty('--gate',gate+'%');
chart.innerHTML='<div class="col"><div>7-bit fit</div><div class="scale"><div>20</div></div><span>e₂</span><span>e₁</span><span>λ<sub>eff</sub></span></div>';
for (const [label,e1,e2,eff] of rows){
const row=document.createElement('div');row.className='entry';row.title=label+' · e₂ '+e2.toFixed(7)+' mHa · e₁ '+e1.toFixed(7)+' mHa · λ '+eff.toFixed(6);
row.innerHTML='<b>'+label+'</b><div class="graph" aria-hidden="true"><div class="seg" style="width:'+100*Math.min(20,e2)/max+'%"></div><div class="tail" style="width:'+100*Math.max(0,e2-20)/max+'%"></div></div><span class="v">'+e2.toFixed(3)+'</span><span>'+e1.toFixed(3)+'</span><span>'+eff.toFixed(2)+'</span>';chart.append(row)}
document.querySelector('.note').textContent=note;}
data.forEach(([l],i)=>{const b=document.createElement('button');b.textContent=l;b.onclick=()=>draw(i);document.querySelector('nav').append(b)});draw(0)
</script></body></html>"""
Path('release/accuracy.html').write_text(html.replace('DATA',json.dumps(panels)),encoding='utf-8')

