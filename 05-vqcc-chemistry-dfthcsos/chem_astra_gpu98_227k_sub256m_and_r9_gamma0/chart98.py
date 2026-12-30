# SPDX-License-Identifier: Apache-2.0
"""Compact, self-contained view of the measured error curves."""
from working_set import limit_rss
limit_rss(1038)
import json
from pathlib import Path
D=Path(__file__).parent
def read(n):return json.loads((D/n).read_text(encoding='utf-8'))
def val(n):return 1000*read('runs/'+n+'/cpu.json')['official']['error_2']
r11=[val('start137')]+[val('depth/k'+str(k)) for k in (152,167,182,197,212,227)]
r9=[val('start9')]+[val('depth9/k'+str(k)) for k in (77,92,107,122,137)]
lock=read('runs/SHL1280_early/cpu.json')['rows']
old=read('baseline98.json')['lock_curve']
v=read('independent_best.json')
s=v['projected_score'];base=read('baseline98.json')['reference96']['projected_score']
datasets=[
 dict(title='11 groups',labels=['137k','152k','167k','182k','197k','212k','227k'],x='Continuous steps',sets=[['11/127/37',r11]],ticks=[10.75,10.85,10.95,11.05,11.15],message='The 90k extension reduced continuous error by %.4f mHa.'%(r11[0]-r11[-1])),
 dict(title='9 groups',labels=['62k','77k','92k','107k','122k','137k'],x='Continuous steps, using the requested labels',sets=[['9/127/48',r9]],ticks=[12.8,13.3,13.8,14.3,14.8],gate=13.0,message='The 137k state finished %.4f mHa below the probe threshold.'%(13-r9[-1])),
 dict(title='Grid',labels=[f"{t['locked']:,}" for t in lock],x='Locked words at each checkpoint',sets=[['Astra 98',[t['e2_mHa'] for t in lock]],['Astra 96',[t['e2_mHa'] for t in old]]],ticks=[11,13,15,17,19],message='The completed 227k grid reduced two-body error by %.4f mHa before refitting.'%(old[-1]['e2_mHa']-lock[-1]['e2_mHa']))]
page="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><style>
* {box-sizing:border-box}body{margin:0;color:var(--foreground,#202938);font-family:var(--font-sans,system-ui);font-size:13px;font-variant-numeric:tabular-nums}header{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}strong{font-size:14px}nav{display:flex;gap:3px}button{background:none;color:inherit;font:inherit;border:1px solid transparent;border-radius:6px;padding:4px 8px;cursor:pointer}button[aria-pressed=true]{border-color:var(--border,#bbb);background:var(--secondary,#eee)}svg{width:100%;height:218px;display:block;touch-action:pan-y}svg text{font:11px var(--font-sans,system-ui);fill:currentColor}#value{height:28px;display:flex;flex-wrap:wrap;gap:12px;align-items:center;font-size:12px}#axis{color:var(--muted-foreground,#737b87);font-size:11px;text-align:center}#note{line-height:1.55;margin-top:8px}#value span{white-space:nowrap}i{display:inline-block;width:8px;height:8px;border-radius:100%;margin-right:5px}
</style><header><strong>CPU error · mHa</strong><nav aria-label="Trajectory"></nav></header><div id="value" aria-live="polite"></div><svg tabindex="0" role="img"></svg><div id="axis"></div><div id="note"></div>
<script>
const data=DATA98, col=['var(--chart-1,#036e77)','var(--chart-3,#cc8836)'], $=id=>document.querySelector(id), svg=$('svg');
let series=2, index=5;
for(let i=0;i<3;i++){let b=document.createElement('button');b.textContent=data[i].title;b.onclick=()=>{series=i;index=data[i].labels.length-1;draw()};$('nav').append(b)}
function draw(){
 const t=data[series], N=t.labels.length, W=svg.clientWidth,L=43,R=W-28, y=v=>183-165*(v-t.ticks[0])/(t.ticks.at(-1)-t.ticks[0]),x=i=>L+i*(R-L)/(N-1);
 [...$('nav').children].forEach((b,i)=>b.setAttribute('aria-pressed',String(i===series)));
 $('#axis').textContent=t.x;$('#note').textContent=t.message;
 $('#value').innerHTML='<b>'+t.labels[index]+'</b>'+t.sets.map(([name,arr],j)=>'<span><i style="background:'+col[j]+'"></i>'+name+' &nbsp; '+arr[index].toFixed(4)+'</span>').join('');
 let html='';
 for(let v of t.ticks)html+='<path d="M'+L+' '+y(v)+' H'+R+'" stroke="currentColor" opacity=".13"/><text x="'+(L-8)+'" y="'+(y(v)+4)+'" text-anchor="end">'+v+'</text>';
 if(t.gate)html+='<path d="M'+L+' '+y(t.gate)+' H'+R+'" stroke="currentColor" stroke-dasharray="4,4" opacity=".6"/><text x="'+(L+4)+'" y="'+(y(t.gate)-6)+'">13.0 gate</text>';
 t.labels.forEach((v,i)=>{if(W>=370||i%2===0||i===N-1)html+='<text x="'+x(i)+'" y="207" text-anchor="middle" opacity="'+(i===index?1:.7)+'">'+v+'</text>'});
 html+='<path d="M'+x(index)+' 12 V184" stroke="currentColor" opacity=".22" stroke-dasharray="3,3"/>';
 t.sets.forEach(([n,a],j)=>{html+='<polyline stroke="'+col[j]+'" stroke-width="2.1" fill="none" stroke-linejoin="round" points="'+a.map((v,i)=>x(i)+','+y(v)).join(' ')+'"/>';a.forEach((v,i)=>html+='<circle cx="'+x(i)+'" cy="'+y(v)+'" r="'+(i===index?4.3:2.8)+'" fill="'+col[j]+'"><title>'+n+' · '+v.toFixed(7)+' mHa</title></circle>')});
 svg.innerHTML=html;svg.setAttribute('aria-label',t.title+'. '+t.message+' Use arrow keys for the next checkpoint.')
}
svg.onpointermove=e=>{let n=data[series].labels.length,k=Math.round((e.clientX-svg.getBoundingClientRect().left-43)*(n-1)/(svg.clientWidth-71));k=Math.min(n-1,Math.max(0,k));if(k!==index){index=k;draw()}};
svg.onkeydown=e=>{if(['ArrowRight','ArrowLeft'].includes(e.key)){e.preventDefault();index=Math.min(data[series].labels.length-1,Math.max(0,index+(e.key==='ArrowRight'?1:-1)));draw()}};
new ResizeObserver(draw).observe(svg);draw();
</script></html>""".replace('DATA98',json.dumps(datasets))
(D/'curves98.html').write_text(page,encoding='utf-8')
