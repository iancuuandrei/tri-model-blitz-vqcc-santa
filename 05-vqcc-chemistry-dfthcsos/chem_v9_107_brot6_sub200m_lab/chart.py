# SPDX-License-Identifier: Apache-2.0
from summarize import *
s=read('results')
r=s['unrestricted_mHa']
data=dict(x=DS,curves=[r['omp'],r['joint'],r['best']])
html="""<!doctype html><html><head><meta charset="utf-8"><style>
body{margin:0;color:var(--foreground,#333);font:13px var(--font-sans,sans-serif)}
header{display:flex;flex-wrap:wrap;gap:8px 18px;font-size:12px}
header span::before{content:'';display:inline-block;width:10px;height:3px;margin:0 6px 3px 0;background:var(--color)}
svg{width:100%;height:258px;display:block;margin:6px 0}text{font-size:11px;fill:currentColor}p{margin:0;font-size:12px;color:var(--muted-foreground,#777)}
</style></head><body>
<header><span style="--color:var(--chart-3,#937)">Single-mode OMP</span>
<span style="--color:var(--chart-2,#989)">Joint pursuit</span><span style="--color:var(--chart-1,#089)">Best native six-bit</span></header>
<svg role="img" aria-label="Span error in millihartree on a log scale across seven dictionary sizes. Best result at 1920 vectors is 19.43."></svg>
<p>Full-matrix span error in mHa, log scale. Each point on the best curve uses the lowest measured error at that size.</p>
<script>const d=DATA,s=document.querySelector('svg');
function plot(){
let w=s.clientWidth, right=w-55, X=x=>44+(x-400)*(right-44)/1520,Y=v=>229-205*Math.log(v/10)/Math.log(200),h='';
function txt(x,y,t,a="start"){return '<text x="'+x+'" y="'+y+'" text-anchor="'+a+'">'+t+'</text>'}
for(let y of [14,22,50,100,200,500,1000,2000]){ h+='<path d="M44 '+Y(y)+' H'+right+'" stroke="currentColor" opacity="'+(y<30?.55:.14)+'" '+(y<30?'stroke-dasharray="4 3"':'')+' />'+txt(37,Y(y)+4,y,'end');}
for(let x of (w<480?[400,800,1143,1512,1920]:d.x)){h+=txt(X(x),247,x,'middle')}
let cs=['var(--chart-3,#937)','var(--chart-2,#989)','var(--chart-1,#089)'];
d.curves.forEach((v,i)=>{const a=v.map((y,j)=>[X(d.x[j]),Y(y)]);
h+='<polyline points="'+a.map(t=>t.join(',')).join(' ')+'" fill="none" stroke="'+cs[i]+'" stroke-width="'+(i===2?2.8:1.6)+'"/>';
a.forEach(([x,y],j)=>h+='<circle cx="'+x+'" cy="'+y+'" r="3" fill="'+cs[i]+'"><title>'+d.x[j]+' vectors, '+v[j].toFixed(3)+' mHa</title></circle>');
h+=txt(right+6,Y(v.at(-1))+4,v.at(-1).toFixed(2));})
s.innerHTML=h;}
plot();new ResizeObserver(plot).observe(s);</script></body></html>"""
Path('comparison.html').write_text(html.replace('<html>','<html><!-- SPDX-License-Identifier: Apache-2.0 -->').replace('DATA',json.dumps(data)),encoding='utf-8')


