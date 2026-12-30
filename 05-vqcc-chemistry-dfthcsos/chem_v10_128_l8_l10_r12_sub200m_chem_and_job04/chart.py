# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import json
z=json.loads(Path('results.json').read_text())
data={}
for n in ('15','24'):
    data[n]={}
    for r,l in ((12,12),(16,10),(20,8),(16,8),(14,8),(12,8)):
        pts=[]
        for k in (1,2,4,6,8,10,12,14):
            rec=z['soft_curves'][f'soft_{n}_{r}_{l}_{k}']
            pts.append([round(rec['e2'],3),round(rec['discrete']['e2'],3)])
        data[n][f'r{r} L{l}']=pts
text="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>FeMoCo follower chemistry</title>
<style>
*{box-sizing:border-box}body{margin:0;color:var(--foreground,#233140);font:13px var(--font-sans,system-ui)}
header{display:flex;align-items:center;flex-wrap:wrap;gap:6px;margin:6px 0 10px}strong{font-size:15px;margin-right:auto}
select{font:inherit;color:inherit;background:var(--background,#fff);border:1px solid var(--border,#bbb);border-radius:5px;padding:4px}
svg{display:block;width:100%;height:265px;overflow:visible}text{fill:currentColor;font:11px var(--font-sans,system-ui)}
.legend{display:flex;gap:12px;flex-wrap:wrap}.item{white-space:nowrap;cursor:pointer}
i{display:inline-block;width:16px;background:var(--color);height:3px;margin:0 6px 3px 0}
#note{line-height:1.55;font-size:12px;margin:10px 0 5px}
</style><body><header><strong>Two-body error · mHa</strong>
<select id="shape" aria-label="Shape"><option value="15">15/95/29</option><option value="24">24/63/24</option></select>
<select id="mode" aria-label="Refit"><option value="0">Partial lock</option><option value="1">All words rounded</option></select></header>
<div id="legend" class="legend"></div>
<svg id="plot" role="img" aria-label="Measured two-body error versus followers, log scale"></svg>
<div id="note">Log scale. The dashed line marks 20 mHa. Partial locks include each follower and its predecessor. All 75 angles are discrete at 14 followers.</div>
<script>
const data=DATA,ks=[1,2,4,6,8,10,12,14],colors=['#197bc2','#cb6932','#05886d','#ac55bb','#a68a12','#d64675'];
const el=id=>document.getElementById(id),plot=el('plot');
let focus=-1;
function render(){
 const w=plot.clientWidth, h=265, x=k=>45+(k-1)*(w-60)/13, y=v=>223-Math.log(v/16)/Math.log(2200/16)*207;
 const rows=Object.entries(data[el('shape').value]),mode=+el('mode').value;
 let html='';
 for(let v of [20,50,100,200,500,1000,2000]){
 const yp=y(v);
 html+='<text x="37" y="'+(yp+4)+'" text-anchor="end">'+v+'</text><path d="M45 '+yp+'H'+(w-10)+'" opacity="'+(v===20?.8:.16)+'" stroke="currentColor" '+(v===20?'stroke-dasharray="4 4"':'')+'/>';
 }
 for(let k of ks)html+='<text x="'+x(k)+'" y="238" text-anchor="middle">'+k+'</text>';
 html+='<text x="'+((w+35)/2)+'" y="259" text-anchor="middle">Simultaneous followers</text>';
 rows.forEach(([label,p],i)=>{
 html+='<g stroke="'+colors[i]+'" opacity="'+(focus<0||focus===i?1:.13)+'"><polyline stroke-width="2.1" fill="none" points="'+p.map((pt,j)=>x(ks[j])+','+y(pt[mode])).join(' ')+'"/>';
 p.forEach((v,j)=>{html+='<circle r="3.3" cx="'+x(ks[j])+'" cy="'+y(v[mode])+'" fill="'+colors[i]+'"><title>'+label+', k = '+ks[j]+', '+v[mode]+' mHa</title></circle>';});html+='</g>';});
 plot.innerHTML=html;
}
Object.keys(data['15']).forEach((label,i)=>{
 let item=document.createElement('span'); item.className='item';item.tabIndex=0;
 item.innerHTML='<i style="--color:'+colors[i]+'"></i>'+label;
 item.onmouseenter=item.onfocus=()=>{focus=i;render()};item.onmouseleave=item.onblur=()=>{focus=-1;render()};
 el('legend').appendChild(item);});
el('shape').onchange=el('mode').onchange=render;
window.addEventListener('resize',render);render();
</script></body></html>"""
Path('curves.html').write_text(text.replace('DATA',json.dumps(data)),encoding='utf-8')
