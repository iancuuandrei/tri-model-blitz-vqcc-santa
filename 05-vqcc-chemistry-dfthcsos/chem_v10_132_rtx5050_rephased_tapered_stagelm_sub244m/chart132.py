# SPDX-License-Identifier: Apache-2.0
from report132 import *
import sys
a,b=[receipt(k+'_trajectory') for k in ('J1_k3','B1_k3')]
points=[[0,0,15.38815958237145,17.47555158742844,17.941847710116672,16.909683102271323]]
for x,y in zip(a,b):
    if 'e1' in x and x['stage']>1:
        points.append([x['stage'],x['locked'],x['e1'],x['e2'],y['e1'],y['e2']])
complete='--test' not in sys.argv
if complete:
    ends=[receipt('raw_'+k)['checks'][1] for k in ('J1_k3','B1_k3')]
    assert len(a)==len(b)==180 and all(not x['strict_pass'] for x in ends)
    final=[[x['e1_mHa'],x['e2_mHa']] for x in ends]
else:final=None
html="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>FeMoCo · Rephased prefix</title><style>
:root{--ink:var(--foreground,#202a39);--mut:var(--muted-foreground,#687381);--line:var(--border,#d6dae0);--a:var(--chart-1,#2774bf);--b:var(--chart-2,#d47224);--err:var(--destructive,#b44236)}
body{margin:0;color:var(--ink);font:14px var(--font-sans,system-ui);font-variant-numeric:tabular-nums}
header,.row,.key{display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap}
fieldset{display:flex;gap:2px;border:1px solid var(--line);border-radius:8px;padding:2px;margin:0}
button{color:inherit;border:0;background:transparent;border-radius:6px;cursor:pointer;font:inherit;padding:5px 9px;font-size:12px}
button[aria-pressed=true]{background:var(--secondary,#e2e8ef);color:var(--secondary-foreground,#182b41);font-weight:600}
.key{justify-content:flex-start;gap:15px;margin-top:12px;font-size:12px}
i{display:inline-block;width:9px;height:9px;background:var(--a);border-radius:100%;margin-right:5px}
i.b{background:var(--b);border-radius:0;transform:rotate(45deg)}
svg{width:100%;height:218px;display:block;touch-action:pan-y}svg text{font:12px var(--font-sans,system-ui);fill:var(--mut)}.row{font-size:13px;border-top:1px solid var(--line);padding:9px 0}
#summary{font-size:12px;color:var(--mut);margin-top:5px;line-height:1.55}.u{color:var(--mut);font-size:12px}
@media(max-width:450px){body{font-size:13px}.row{font-size:12px}.key{gap:10px}button{padding:5px 7px}}
</style>
<header><strong id="headline"></strong><fieldset aria-label="Error metric"><button id="two" aria-pressed="true">e₂</button><button id="one" aria-pressed="false">e₁</button></fieldset></header>
<div class="key"><span><i></i>J1 · projected LM</span><span><i class="b"></i>B1 · FP64 LM</span><span class="u">mHa</span></div>
<svg id="plot" role="img" tabindex="0" aria-label="Errors at measured locking stages. Arrow keys select a checkpoint."></svg>
<div id="probe" class="row" aria-live="polite"></div><div id="end" class="row"></div>
<div id="summary">The chart tracks the continuous one-body prefix during two-body locking. Final replay includes both discrete tables and the offset correction.</div>
<script>
const data=POINTS,final=FINALDATA,plot=document.querySelector('#plot'),by=id=>document.getElementById(id);
let col=3,idx=data.findIndex(r=>r[0]===60);if(idx<0)idx=data.length-1;
function fmt(a,b){return '<span><i></i>J1 '+a.toFixed(2)+' &nbsp; <i class="b"></i>B1 '+b.toFixed(2)+'</span>'}
function render(){
 const row=data[idx],w=plot.clientWidth,h=218,x=t=>32+(w-50)*t/180,lo=col===3?15:10,hi=col===3?40:Math.max(25,Math.ceil(Math.max(...data.flatMap(r=>[r[col],r[col+2]]))/5)*5);
 const y=t=>14+(h-48)*(hi-t)/(hi-lo);
 const line=(x,y,X,Y,c,d='')=>'<line x1="'+x+'" x2="'+X+'" y1="'+y+'" y2="'+Y+'" stroke="'+c+'" stroke-dasharray="'+d+'"/>';
 const label=(x,y,value,anchor='middle')=>'<text x="'+x+'" y="'+y+'" text-anchor="'+anchor+'">'+value+'</text>';
 let s='';for(let i=lo;i<=hi;i+=5){s+=line(32,y(i),w-18,y(i),i===20?'var(--err)':'var(--line)',i===20?'4 4':'')+label(24,y(i)+4,i,'end')}
 for(let i=0;i<=180;i+=w<490?60:20)s+=label(x(i),h-12,i);
 s+=line(x(row[0]),14,x(row[0]),h-34,'var(--mut)','2 3');
 for(let j=0;j<2;j++){let color=j?'var(--b)':'var(--a)',path=data.map(r=>x(r[0])+','+y(r[col+j*2])).join(' ');
 s+='<polyline fill="none" stroke="'+color+'" stroke-width="2.4" points="'+path+'"/>';
 data.forEach((r,k)=>{let a=x(r[0]),b=y(r[col+2*j]),rad=(k===idx?6:3.3)-(j?1:0);
 s+=j?'<rect x="'+(a-rad)+'" y="'+(b-rad)+'" width="'+(2*rad)+'" height="'+(2*rad)+'" transform="rotate(45 '+a+' '+b+')" fill="'+color+'"/>':'<circle cx="'+a+'" cy="'+b+'" r="'+rad+'" fill="'+color+'"/>'})}
 s+=label(w-20,y(20)-6,'20 mHa limit','end');
 plot.innerHTML=s;
 by('probe').innerHTML='<span>Stage '+row[0]+' · '+row[1].toLocaleString('en-US')+' fixed</span>'+fmt(row[col],row[col+2]);
 by('end').innerHTML=final?'<strong>Raw FCIDUMP</strong>'+fmt(final[0][col-2],final[1][col-2]):'';
 by('headline').textContent=col===3?'Two-body error by stage':'One-body error by stage';
 by('two').setAttribute('aria-pressed',col===3);by('one').setAttribute('aria-pressed',col===2)
}
by('two').onclick=()=>{col=3;render()};by('one').onclick=()=>{col=2;render()};
plot.onpointermove=plot.onclick=e=>{let v=180*(e.clientX-plot.getBoundingClientRect().left-32)/(plot.clientWidth-50);
 idx=data.reduce((best,row,k)=>Math.abs(row[0]-v)<Math.abs(data[best][0]-v)?k:best,0);render()};
plot.onkeydown=e=>{if(['ArrowRight','ArrowLeft'].includes(e.key)){e.preventDefault();idx=Math.max(0,Math.min(data.length-1,idx+(e.key==='ArrowRight'?1:-1)));render()}};
new ResizeObserver(render).observe(plot);render();
</script></html>""".replace('POINTS',json.dumps(points)).replace('FINALDATA',json.dumps(final))
Path('trajectory.html').write_text(html,encoding='utf8')

