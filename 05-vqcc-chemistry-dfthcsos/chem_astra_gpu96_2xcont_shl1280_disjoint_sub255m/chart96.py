# SPDX-License-Identifier: Apache-2.0
"""Compact self-contained chart of CPU measurements. No network assets."""
from working_set import limit_rss
limit_rss(1038)
from pathlib import Path
import json
D=Path(__file__).parent
from data96 import series
_,_,s1,s2=series()
rows=dict(stage1=s1,stage2=s2)
s=rows['stage1']['continuous']
z=rows['stage2']
data=dict(x=[i['steps']//1000 for i in s],y=[i['e_c_mHa'] for i in s],
    locked=[v['locked'] for v in z['SHL320_deep']],
    y1=[v['e2_mHa'] for v in z['SHL320_deep']],y2=[v['e2_mHa'] for v in z['SHL1280_early']])
html="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Measured chemistry errors</title>
<style>
*{box-sizing:border-box}body{margin:0;color:var(--foreground,#333);font:13px var(--font-sans,system-ui)}
main{display:grid;grid-template-columns:0.86fr 1.14fr;gap:24px}
h3{margin:0 0 6px;font-size:13px;font-weight:600}small{font-size:11px;opacity:.76}
svg{display:block;width:100%;height:166px;overflow:visible}
i{display:inline-block;width:11px;height:3px;vertical-align:middle;border-radius:4px;margin-right:5px}
text{font-family:var(--font-mono,monospace);font-size:10px;fill:currentColor}figure{margin:0;min-width:0}
figcaption{font-size:11px;display:flex;gap:12px;flex-wrap:wrap}
@media (max-width:570px){main{grid-template-columns:1fr;gap:20px}}
</style>
<main><figure><h3>Continuous fit <small> · mHa</small></h3><svg id="depth" role="img" aria-label="CPU error by accepted step count"></svg><figcaption>Accepted steps, zero γ</figcaption></figure>
<figure><h3>Locking error <small> · mHa</small></h3><svg id="grid" role="img" aria-label="Matched two-body errors at six counts of locked words"></svg><figcaption><span><i style="background:var(--chart-3,#bc7243)"></i>SHL320</span><span><i style="background:var(--chart-2,#0e9282)"></i>SHL1280 early</span><small>Locked words</small></figcaption></figure></main>
<script>
const data=DATA;
function draw(id,labels,series,ticks){
 const elem=document.getElementById(id), W=elem.clientWidth,H=166, hi=ticks.at(-1),lo=ticks[0],
 x=i=>36+(W-83)*i/(labels.length-1),y=v=>12+(hi-v)*125/(hi-lo);
 let html='';
 for(const a of ticks){
  html+='<path stroke="currentColor" opacity=".14" d="M32 '+y(a)+'H'+(W-40)+'"/><text text-anchor="end" opacity=".65" x="27" y="'+(y(a)+3)+'">'+a+'</text>';
 }
 labels.forEach((s,i)=>html+='<text x="'+x(i)+'" y="156" opacity=".78" text-anchor="middle">'+s+'</text>');
 series.forEach(([values,color],j)=>{
  html+='<path fill="none" stroke="'+color+'" stroke-width="2.1" stroke-linejoin="round" d="'+values.map((v,i)=>(i?'L':'M')+x(i)+' '+y(v)).join(' ')+'"/>';
  values.forEach((v,i)=>html+='<circle r="3" cx="'+x(i)+'" cy="'+y(v)+'" fill="'+color+'"><title>'+labels[i]+' · '+v.toFixed(6)+' mHa</title></circle>');
  html+='<text x="'+(W-40)+'" y="'+(y(values.at(-1))+(j?10:series.length>1?-3:3))+'" style="fill:'+color+';font-weight:600">'+values.at(-1).toFixed(3)+'</text>';
 });
 elem.innerHTML=html
}
function render(){
 draw('depth',data.x.map(v=>v+'k'),[[data.y,'var(--chart-1,#3776bd)']],[11,11.25,11.5,11.75,12]);
 draw('grid',['332','1,072','3,462','11,182','25,008','104,775'],[[data.y1,'var(--chart-3,#bc7243)'],[data.y2,'var(--chart-2,#0e9282)']],[11,13,15,17,19]);
}
render();window.addEventListener('resize',render)
</script></html>"""
(D/'comparison.html').write_text(html.replace('DATA',json.dumps(data)),encoding='utf-8')

