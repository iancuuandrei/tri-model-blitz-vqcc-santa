# SPDX-License-Identifier: Apache-2.0
"""Small, self-contained view of the reconstructed error trajectory."""
import json
from pathlib import Path
def chart(d):
    W=d['raw_waves']
    names={'B/protected83':'Protected · #83','B/lockR':'Refined','B/cureR':'Refined + alignment','B/cureP':'Protected + alignment'}
    traces=[]
    palette=['#3c76e5','#0b9e8e','#c88400','#a369db']
    at=[80,120,160,240,320]
    for i,(tag,label) in enumerate(names.items()):
        if not all(str(j) in W.get(tag,{}) for j in at): continue
        traces.append(dict(name=label,color=f'var(--chart-{i+1},{palette[i]})',y=[W[tag][str(j)] for j in at]))
    html='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<style>
*{box-sizing:border-box}body{margin:0;color:var(--foreground,#202020);font:13px var(--font-sans,system-ui)}
h3{font-size:15px;font-weight:600;letter-spacing:-.02em;margin:4px 0 5px}
p{margin:2px 0 10px;color:var(--muted-foreground,#666);line-height:1.45;font-size:12px}
#key{display:flex;flex-wrap:wrap;gap:6px 16px}
button{color:inherit;font:inherit;border:0;background:none;display:inline-flex;align-items:center;font-size:12px;gap:6px;padding:3px 0;cursor:pointer}
i{border-radius:1px;width:13px;height:3px}button[aria-pressed=false]{opacity:.4;text-decoration:line-through}
svg{display:block;width:100%;height:265px;overflow:visible}svg text{font:11px var(--font-mono,monospace);fill:currentColor}#values{font-size:12px;display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:7px}
#values strong{font:600 15px var(--font-mono,monospace);display:block;margin-top:3px}
#values div{border-top:2px solid;padding-top:6px}
</style><body><h3>R = 10 · Two-body error during the first lock</h3>
<p>The dashed line marks 20 mHa. Select a wave for exact values, or toggle a series to compare two runs.</p>
<div id="key"></div><svg id="plot" role="img" aria-label="Two-body error in mHa by locking wave"></svg>
<p id="info"></p><div id="values"></div>
<script>
const data=DATA, ticks=[80,120,160,240,320], key=document.querySelector('#key'), svg=document.querySelector('#plot'), vals=document.querySelector('#values')
let j=4
data.forEach((v,i)=>{v.on=true; const b=document.createElement('button');b.innerHTML='<i style="background:'+v.color+'"></i>'+v.name;b.setAttribute('aria-pressed','true');b.onclick=()=>{if(v.on&&data.filter(z=>z.on).length===1)return;v.on=!v.on;b.setAttribute('aria-pressed',v.on);draw()};key.append(b)})
function draw(){
 const w=svg.clientWidth,L=29,R=w-18,T=12,B=230,lo=12,hi=Math.max(24,Math.ceil(Math.max(...data.flatMap(s=>s.y)))+1)
 const X=x=>L+(R-L)*(x-80)/240, Y=y=>B-(B-T)*(y-lo)/(hi-lo)
 let s=''
 for(let y=lo;y<=hi;y+=2){
    s+='<line x1="'+L+'" x2="'+R+'" y1="'+Y(y)+'" y2="'+Y(y)+'" stroke="'+(y===20?'currentColor':'var(--border,#ccc)')+'" stroke-dasharray="'+(y===20?'5 4':'0')+'"/><text x="'+(L-8)+'" text-anchor="end" y="'+(Y(y)+4)+'">'+y+'</text>'
 }
 s+='<line x1="'+X(ticks[j])+'" x2="'+X(ticks[j])+'" y1="'+T+'" y2="'+B+'" stroke="currentColor" opacity=".22"/>'
 data.filter(v=>v.on).forEach(v=>{
    s+='<polyline fill="none" stroke="'+v.color+'" stroke-width="2.3" stroke-linejoin="round" points="'+v.y.map((y,i)=>X(ticks[i])+','+Y(y)).join(' ')+'"/>'
    v.y.forEach((y,i)=>{s+='<circle cx="'+X(ticks[i])+'" cy="'+Y(y)+'" r="'+(i===j?4.7:3)+'" fill="'+v.color+'"/>'})
 })
 ticks.forEach((x,i)=>{s+='<text x="'+X(x)+'" y="250" text-anchor="middle" opacity="'+(i==j?1:.72)+'">'+x+'</text>'})
 svg.innerHTML=s
 document.querySelector('#info').textContent='Wave '+ticks[j]+'  ·  '+(j===4?'7-bit grid, before one-body recovery':'52-bit diagnostic of a partially locked state')
 vals.innerHTML=data.filter(v=>v.on).map(v=>'<div style="border-color:'+v.color+'">'+v.name+'<strong>'+v.y[j].toFixed(4)+'</strong></div>').join('')
}
svg.onpointerdown=e=>{const fraction=Math.max(0,Math.min(1,(e.clientX-svg.getBoundingClientRect().left-29)/(svg.clientWidth-47))); const close=ticks.map(x=>Math.abs(x-(80+240*fraction)));j=close.indexOf(Math.min(...close));draw()}
new ResizeObserver(draw).observe(svg);draw()
</script></body></html>'''
    Path('comparison.html').write_text(html.replace('DATA',json.dumps(traces)),encoding='utf8')
if __name__=='__main__':chart(json.loads(Path('ledger90.json').read_text()))

