# SPDX-License-Identifier: Apache-2.0
"""Create the self-contained Q²T sweep visualization."""
import csv,json
from pathlib import Path
root=Path(__file__).resolve().parent
points=[[int(r['Q']),int(r['T']),float(r['zero_error_static_price'])/1e9] for r in csv.DictReader((root/'hybrid/post_0_8/sweep.csv').open()) if r['T']]
assert len(points)==52 and min(points,key=lambda x:x[2])==points[0]
html="""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>DQI resource sweep</title>
<style>
*{box-sizing:border-box}body{margin:0;font:14px/1.45 var(--font-sans,system-ui);color:var(--foreground,#192421)}
.head{display:flex;align-items:end;justify-content:space-between;gap:12px;flex-wrap:wrap}
h2{font-size:16px;line-height:1.35;letter-spacing:-.3px;margin:0;font-weight:650}
p{margin:3px 0 0;font-size:12px;color:var(--muted-foreground,#6e7774)}
#graph{height:228px;position:relative;margin:10px 0 0}svg{display:block;width:100%;height:228px;touch-action:pan-y}
svg text{font:11.5px var(--font-sans,system-ui);fill:var(--muted-foreground,#68716f)}
.grid{stroke:var(--border,#d8deda);stroke-width:1}
.cost{stroke:var(--chart-1,#087962);stroke-width:2.6;fill:none;stroke-linejoin:round}
.pip{fill:var(--chart-1,#087962);stroke:var(--background,#fff);stroke-width:1.7}
.guide{stroke:var(--foreground,#222);stroke-dasharray:3 3;opacity:.5}
.limit{stroke:var(--warning,#b27226);stroke-dasharray:5 4}
svg .target{fill:var(--warning,#a76314);font-weight:550}
#point{font-weight:600;font-size:13px;font-variant-numeric:tabular-nums}
input{width:100%;accent-color:var(--chart-1,#087962);margin:3px 0 5px}
</style>
<body><div class="head"><div><h2>Cost of retaining more products</h2><p>52 allocation plans before gate merging</p></div>
<div id="point" aria-live="polite"></div></div>
<div id="graph"><svg role="img" aria-label="The lowest modeled cost is 314.20 billion at 889 qubits. Costs rise to 348.24 billion at 940 qubits."></svg></div>
<input type="range" min="889" max="940" step="1" value="889" aria-label="Qubits">
<p>The model charges every static gate and assumes zero failed shots. The schedule requires at least 889 qubits. Official scores use the mean number of executed gates.</p>
<script>
const data=DATA, svg=document.querySelector('svg'), range=document.querySelector('input'), read=document.querySelector('#point');
function draw(){
 const n=range.value-889,selected=data[n],w=Math.max(270,svg.getBoundingClientRect().width),L=42,R=w-17,
 X=q=>L+(q-889)*(R-L)/51,Y=v=>194-(v-300)*3.36;
 let s='';
 const line=(x,y,j,k,c)=>'<line class="'+c+'" x1="'+x+'" y1="'+y+'" x2="'+j+'" y2="'+k+'"/>';
 const label=(x,y,t,a='start',c='')=>'<text x="'+x+'" y="'+y+'" text-anchor="'+a+'" class="'+c+'">'+t+'</text>';
 for(let v=300;v<=350;v+=10)s+=line(L,Y(v),R,Y(v),'grid')+label(L-7,Y(v)+4,v+'B','end');
 for(let q of (w<400?[889,905,920,940]:[889,900,910,920,930,940]))s+=label(X(q),216,q,'middle');
 s+=line(L,Y(304.51),R,Y(304.51),'limit')+label(R-2,Y(304.51)-6,'304.51B target','end','target');
 s+='<polyline class="cost" points="'+data.map(d=>X(d[0])+','+Y(d[2])).join(' ')+'"/>';
 s+=line(X(selected[0]),Y(selected[2])+4,X(selected[0]),194,'guide');
 s+='<circle class="pip" cx="'+X(selected[0])+'" cy="'+Y(selected[2])+'" r="5"/>';
 svg.innerHTML=s;
 read.innerText=selected[0]+' qubits  ·  '+selected[1].toLocaleString('en-US')+' T  ·  '+selected[2].toFixed(2)+'B';
}
function move(e){const a=svg.getBoundingClientRect();range.value=Math.round(889+51*(e.clientX-a.left-42)/(a.width-59));draw()}
range.oninput=draw;svg.onpointerdown=move;svg.onpointermove=e=>{if(e.pointerType==='mouse'||e.buttons)move(e)};new ResizeObserver(draw).observe(svg);draw();
</script></body></html>"""
(root/'resources.html').write_text(html.replace('DATA',json.dumps(points)),encoding='utf-8')
