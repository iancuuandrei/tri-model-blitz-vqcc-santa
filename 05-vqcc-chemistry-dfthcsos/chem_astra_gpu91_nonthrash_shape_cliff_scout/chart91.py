# SPDX-License-Identifier: Apache-2.0
"""A local interactive plot of verified continuous measurements."""
import json
from pathlib import Path
def render(trials):
    data={}
    for x in trials:
        data.setdefault(x['shape'],[]).append([x['signed_steps']//1000,x['e_c_mHa'],x['lambda_eff'],x['raw_e_c_mHa']])
    series=sorted(data.items(),key=lambda z:z[1][-1][1])
    html="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>FeMoCo continuous shape scout</title>
<style>
*{box-sizing:border-box}
body{margin:0;color:var(--foreground,#20252c);font:13px var(--font-sans,system-ui)}
h3{font-size:15px;letter-spacing:-.02em;margin:4px 0 6px}
p{font-size:12px;color:var(--muted-foreground,#646d79);line-height:1.55;margin:5px 0 10px}
#rows{display:grid;gap:2px}
button{color:inherit;font:inherit;cursor:pointer;background:none;border:0}
.line{width:100%;display:grid;grid-template-columns:82px 1fr 78px 38px;align-items:center;text-align:left;gap:8px;padding:5px 4px;line-height:18px;border-radius:5px}
.line:hover,.line[aria-pressed=true]{background:var(--secondary,#edf1f4)}
.num,.item,.step,.tick{font:12px var(--font-mono,monospace);font-variant-numeric:tabular-nums}
.num,.step{text-align:right}
.track{height:8px;border-radius:2px;position:relative;background:var(--border,#e6eaed)}
.fill{height:100%;border-radius:2px}
.limit{position:absolute;top:-7px;bottom:-7px;width:0;border-left:1.4px dashed currentColor}
.step,.head,.muted,.tick{color:var(--muted-foreground,#687684)}
.head{font-size:11px;padding:0 4px}
.head .track{height:13px;background:none}
.tick{position:absolute;transform:translateX(-50%);font-size:11px}
#detail{border-top:1px solid var(--border,#d9dee4);margin-top:12px;padding-top:12px}
#detail b{font-size:13px}
.table{display:grid;grid-template-columns:minmax(73px,1fr) repeat(4,1fr);align-items:center;gap:6px;padding:5px 0}
.table span{text-align:right;font:12px var(--font-mono,monospace)}
.table label{font-size:12px;text-align:left}
@media(max-width:440px){.line{grid-template-columns:72px 1fr 64px 32px;gap:4px}.table span,.num,.item,.step{font-size:11px}.table{gap:2px}.tick{font-size:10px}}
</style>
<body><h3>FeMoCo76o113e · Gap-corrected continuous error</h3>
<p>The dashed line marks the 13 mHa gate. Bars show final CPU measurements on a log scale starting at 10 mHa. Amber indicates error above 20 mHa.</p>
<div id="rows"></div><div id="detail" aria-live="polite"></div>
<script>
const data=SERIES_DATA
const rows=document.getElementById('rows'), detail=document.getElementById('detail')
const lo=10,hi=Math.max(200,...data.map(a=>a[1].at(-1)[1]*1.07))
const pos=x=>Math.max(0,100*Math.log(x/lo)/Math.log(hi/lo))
const rule='<div class="limit" style="left:'+pos(13)+'%"></div>'
const ticks=[13,30,70,160]
rows.innerHTML='<div class="line head"><div>R / B / C</div><div class="track">'+ticks.map(v=>'<span class="tick" style="left:'+pos(v)+'%">'+v+'</span>').join('')+'</div><div style="text-align:right">mHa</div><div style="text-align:right">Steps</div></div>'
const buttons=[]
function select(i){
 buttons.forEach((b,j)=>b.setAttribute('aria-pressed',j===i))
 const [name,pts]=data[i]
 function line(title,k,d){return '<div class="table"><label>'+title+'</label>'+[5,10,15,30].map(t=>{const p=pts.find(q=>q[0]===t);return '<span>'+(k===0?t+'k':p?p[k].toFixed(d):'—')+'</span>'}).join('')+'</div>'}
 detail.innerHTML='<b>'+name+' · Signed L-BFGS checkpoints</b>'+line('Steps',0)+line('Raw mHa',3,3)+line('Corrected',1,3)+line('λ_eff',2,5)+'<p>'+(pts.at(-1)[0]===15?'Stopped early after a drop of '+(pts[1][1]-pts[2][1]).toFixed(4)+' mHa from 10k to 15k. ': 'Completed 30,000 signed steps. ')+ 'Choose a shape above to inspect its trajectory.</p>'
}
data.forEach(([name,pts],i)=>{
 const [step,x]=pts.at(-1)
 const b=document.createElement('button')
 b.className='line'
 const color=x<=13?'var(--success,#148463)':x<20?'var(--chart-1,#3776bd)':'var(--chart-3,#bc7d36)'
 b.innerHTML='<span class="item">'+name+'</span><div class="track"><div class="fill" style="width:'+pos(x)+'%;background:'+color+'"></div>'+rule+'</div><span class="num">'+x.toFixed(4)+'</span><span class="step">'+step+'k</span>'
 b.onclick=()=>select(i);rows.append(b);buttons.push(b)
})
select(0)
</script></body></html>"""
    return html.replace('SERIES_DATA',json.dumps(series,separators=(',',':')))
if __name__=='__main__':
    from ledger91 import collect,HERE
    (HERE/'comparison.html').write_text(render(collect()[0]),encoding='utf-8')
