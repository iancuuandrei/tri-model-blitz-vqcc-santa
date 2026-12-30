# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import json
from working_set import limit_rss
limit_rss(1040)
w=Path(__file__).parent
d=json.loads((w/'RESULTS.json').read_text())
def both(team):
    return [[v['e1_mHa'],v['e2_mHa']] for v in team]
def pick(c,n,k):
    return next(t['sample'] for t in d['disjoint_ladder'] if t['C']==c and t['lock_count']==n and t['unit_ccx']==k)
r=[]
for text,n,k in [('2 × 183',2,183),('4 × 183',4,183),('2 × 132',2,132)]:
    r.append([text,both([pick(c,n,k) for c in [37,42]])])
r.append(['2 × 183 + 238',both([next(v for v in d['passing_tables'] if v['shape'].endswith(str(c)) and v['full_ccx']==total) for c,total in [(37,3923),(42,3920)]])])
html="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<style>
*{box-sizing:border-box}body{margin:0;color:var(--foreground,#202830);font-family:var(--font-sans,system-ui);font-size:13px;font-variant-numeric:tabular-nums}
.head,.legend,.buttons{display:flex;align-items:center;gap:12px;flex-wrap:wrap}.head{justify-content:space-between;margin:2px 0 10px}.head strong{font-size:15px;letter-spacing:-.25px}.buttons{gap:2px}
button{color:inherit;border:1px solid transparent;border-radius:6px;padding:4px 8px;font:inherit;background:transparent;cursor:pointer}
button[aria-pressed=true]{border-color:var(--border,#bbb);background:var(--secondary,#eee);font-weight:600}
.legend{font-size:12px;margin:6px 0 11px}.chip{display:inline-block;width:10px;height:10px;border-radius:2px;background:var(--chart-1,#377bb4);margin-right:5px}
.chip.b,.fill.b{background:var(--chart-2,#d68937)}
.grid{display:grid;grid-template-columns:106px 1fr 65px;align-items:center;column-gap:9px}.group{height:56px;border-top:1px solid var(--border,#ddd)}
.name{font-weight:550;white-space:nowrap}.plot{position:relative;display:flex;flex-direction:column;justify-content:center;gap:5px;height:55px}
.fill{height:10px;background:var(--chart-1,#377bb4);border-radius:0 2px 2px 0}.plot:after{content:'';position:absolute;top:0;bottom:0;left:55.55556%;border-left:1.5px dashed var(--foreground,#202830)}
.val{font-family:var(--font-mono,monospace);text-align:right;font-size:12px;line-height:18px}
.scale{height:23px;position:relative;font-size:11px;opacity:.85}.scale span{position:absolute;white-space:nowrap;transform:translateX(-50%);bottom:3px}
.scale span:first-child{transform:none;left:0}.scale span:last-child{transform:translateX(-100%);left:100%}.scale b{font-weight:650}
.note{font-size:12px;line-height:1.45;opacity:.82;margin-top:8px}@media(max-width:450px){.grid{grid-template-columns:86px 1fr 57px;column-gap:5px}.name,.val{font-size:11px}.head{gap:4px}.legend{gap:10px}.scale{font-size:10px}}
</style>
<body><div class="head"><strong>FeMoCo errors by loader cost</strong><div class="buttons" role="group" aria-label="Error to display">
<button aria-pressed="true">Larger error</button><button aria-pressed="false">e₁</button><button aria-pressed="false">e₂</button></div></div>
<div class="legend"><span><i class="chip"></i>37 copies</span><span><i class="chip b"></i>42 copies</span><span>Raw FCIDUMP · mHa</span></div>
<div class="grid"><span>CCX</span><div class="scale"><span>0</span><span style="left:55.55556%"><b>20 limit</b></span><span>36</span></div></div>
<div id="bars" aria-live="polite"></div><div class="note">The fourth row adds one odd transition. Each error must stay at or below 20 mHa. All eight displayed tables meet the normalization and gap limits.</div>
<script>
const data=DATA;
function draw(i){
 document.querySelectorAll('button').forEach((b,j)=>b.setAttribute('aria-pressed',j===i));
 let bars=document.getElementById('bars');bars.replaceChildren();
 for(const [name,values] of data){
  let group=document.createElement('div');group.className='grid group';
  let v=values.map(pair=>i===0?Math.max(...pair):pair[i-1]);
  group.innerHTML='<span class="name">'+name+'</span><div class="plot">'+v.map((x,j)=>'<div class="fill '+(j?'b':'')+'" title="'+(j?'42':'37')+' copies · '+x.toFixed(6)+' mHa" style="width:'+100*x/36+'%"></div>').join('')+'</div><div class="val">'+v.map(x=>x.toFixed(4)).join('<br>')+'</div>';
  bars.append(group);
 }
}
document.querySelectorAll('button').forEach((b,i)=>b.onclick=()=>draw(i));draw(0);
</script></body></html>"""
(w/'comparison.html').write_text(html.replace('DATA',json.dumps(r)),encoding='utf8')
