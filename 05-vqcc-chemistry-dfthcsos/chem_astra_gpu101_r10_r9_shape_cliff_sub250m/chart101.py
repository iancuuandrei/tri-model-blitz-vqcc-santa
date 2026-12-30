# SPDX-License-Identifier: Apache-2.0
"""Render measured errors and only fully replayed score projections."""
from pathlib import Path
import json
from working_set import limit_rss
limit_rss(1038)
root=Path(__file__).parent
r=json.loads((root/'RESULTS.json').read_text(encoding='utf-8'))
curves=[]
for k,v in r['tracks'].items():
    curves.append(dict(label='/'.join(map(str,v['resources']['shape'])),points=[[a['steps']//1000,a['e_c_mHa']] for a in v['continuous']],
       locks=[[a['wave'],a['e2_mHa']] for a in v.get('shl',[])],tree=v['selection']['winner']))
items=[dict(name=z['arm'],score=z['projected_score']/1.e6,ccx=z['symbolic']['ccx']) for z in r['verified_tables']]
doc="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Measured cold continuations and locks</title>
<style>
*{box-sizing:border-box}body{margin:0;color:var(--foreground,#242830);font:13px var(--font-sans,system-ui);font-variant-numeric:tabular-nums}figure{margin:0;min-width:0}figcaption{font-weight:600;letter-spacing:-.15px;margin-bottom:6px}small,.muted{color:var(--muted-foreground,#788291);font-size:11.5px}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(285px,100%),1fr));gap:16px}svg{display:block;width:100%;height:186px;overflow:visible}svg text{font:10.5px var(--font-sans,system-ui);fill:currentColor}header{display:flex;flex-wrap:wrap;gap:8px 18px;font-size:12px;margin-bottom:14px}i{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px}section{margin-top:16px}table{width:100%;border-collapse:collapse;font-size:12px}th,td{text-align:right;border-bottom:1px solid var(--border,#bbb);padding:7px 0}tr:last-child td{border:0}th:first-child,td:first-child{text-align:left}th{font-size:11px;opacity:.72;font-weight:500}td:first-child{width:34%}strong{font-weight:600}.track{position:relative;height:7px;background:var(--border,#ddd);border-radius:3px}.fill{height:100%;background:var(--chart-1,#34836c);border-radius:3px}aside{font-size:11.5px;line-height:1.55;margin-top:8px;opacity:.8}#detail{min-height:20px;margin-top:2px;font-size:12px}circle:focus{outline:none;stroke-width:3}
</style><header id="legend"></header><main><figure><figcaption>Continuous error <small> · mHa</small></figcaption><svg id="c" role="img" aria-label="CPU error after retraction by step count"></svg><small>Signed step label, thousands</small></figure><figure><figcaption>R10 lock error <small> · mHa</small></figcaption><svg id="l" role="img" aria-label="CPU error during angle locking by wave"></svg><small>SHL wave · dashed line at 20 mHa</small></figure></main><div id="detail" aria-live="polite">Select a point for the exact CPU reading.</div><section id="scores"></section>
<script>
const data=CURVES, scored=ITEMS, palette=['var(--chart-1,#287565)','var(--chart-2,#ab6631)','var(--chart-3,#7872bf)']
const $=s=>document.getElementById(s)
$('legend').innerHTML=data.map((s,i)=>'<span><i style="background:'+palette[i]+'"></i>'+s.label+'</span>').join('')
function draw(id,key){
 const target=$(id), width=target.clientWidth||320,height=186, all=data.flatMap(x=>x[key])
 if(!all.length)return
 const lo=Math.floor(Math.min(...all.map(x=>x[1]))*2)/2,hi=key=='locks'?Math.max(20.5,Math.ceil(Math.max(...all.map(x=>x[1])))):Math.ceil(Math.max(...all.map(x=>x[1]))*2)/2
 const a=Math.min(...all.map(x=>x[0])),b=Math.max(...all.map(x=>x[0]))
 let X=t=>36+(t-a)/(b-a)*(width-57),Y=v=>height-24-(v-lo)/(hi-lo)*(height-40),s=''
 function text(x,y,label,align='end'){return '<text x="'+x+'" y="'+y+'" text-anchor="'+align+'" opacity=".78">'+label+'</text>'}
 let ticks=key=='locks'?[12,14,16,18,20].filter(y=>y>=lo&&y<=hi):Array.from({length:Math.round((hi-lo)*2)+1},(_,i)=>lo+i*.5)
 for(let t of ticks)s+='<path d="M32 '+Y(t)+'H'+(width-14)+'" stroke="currentColor" opacity="'+(key=='locks'&&t===20?.55:.13)+'" stroke-dasharray="'+(key=='locks'&&t===20?'4 4':'0')+'"/>'+text(27,Y(t)+4,t.toFixed(key=='locks'?0:1))
 for(const t of key=='locks'?[240,488,736,984,1144]:[62,92,122,152,182,212])if(t>=a&&t<=b)s+=text(X(t),height-4,t,'middle')
 data.forEach((v,i)=>{const pp=v[key],col=palette[i]; if(!pp.length)return
 s+='<polyline stroke="'+col+'" fill="none" stroke-width="2.3" stroke-linejoin="round" points="'+pp.map(([t,y])=>X(t)+','+Y(y)).join(' ')+'"/>'
 pp.forEach(([t,y])=>{let label=v.label+' · '+t+(key=='locks'?' waves':'k steps')+' · '+y.toFixed(12)+' mHa'
 s+='<circle tabindex="0" aria-label="'+label+'" cx="'+X(t)+'" cy="'+Y(y)+'" r="3.5" stroke="'+col+'" stroke-width="1.5" fill="var(--background,#fff)"><title>'+label+'</title></circle>'})})
 target.innerHTML=s
 target.querySelectorAll('circle').forEach(p=>['focus','mouseenter','click'].forEach(ev=>p.addEventListener(ev,()=>$('detail').textContent=p.getAttribute('aria-label'))))
}
function render(){draw('c','points');draw('l','locks')}
if(scored.length){
 let lo=Math.floor(scored[0].score-1),hi=Math.ceil(Math.max(...scored.map(z=>z.score))+1)
 $('scores').innerHTML='<strong>Replayed tables</strong><table><thead><tr><th>Table</th><th></th><th>CCX/pass</th><th>Projected</th></tr></thead><tbody>'+scored.map(z=>'<tr><td>'+z.name+'</td><td style="width:24%"><div class="track"><div class="fill" style="width:'+100*(z.score-lo)/(hi-lo)+'%"></div></div></td><td>'+z.ccx.toLocaleString('en-US')+'</td><td>'+z.score.toFixed(3)+'M</td></tr>').join('')+'</tbody></table><aside>Bars span '+lo+'–'+hi+'M. Lower scores are better. Chemistry and both symbolic decoders passed. No salt certification.</aside>'
}
render();window.addEventListener('resize',render)
</script></html>"""
(root/'curves101.html').write_text(doc.replace('CURVES',json.dumps(curves)).replace('ITEMS',json.dumps(items)),encoding='utf-8')
