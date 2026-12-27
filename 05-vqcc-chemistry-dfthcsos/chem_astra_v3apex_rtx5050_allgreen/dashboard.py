# SPDX-License-Identifier: Apache-2.0
"""Offline chart of numerical gates and modeled loader scenarios from the audited receipts."""
import json
from pathlib import Path
base=Path(__file__).resolve().parent
def build(data):
    ordered=sorted(data["released"],key=lambda n:(n!="submission.npz","pruned" in n,n))
    values=[]
    for name in ordered:
        rec=data["released"][name]
        m=rec["official"]
        values.append(dict(name=name,shape="/".join(map(str,rec["shape"])),e1=m["error_1"]*1e3,e2=m["error_2"]*1e3,
            lam=m["lambda_eff"],active=rec["information"]["active_bits_modulo_affine"],
            scores=[[r["J"],r["Q"],r["T_without_loaders"],r["model_48_score"]/1e6,
                     r["model_neon_score"]/1e6,r["ccx_per_pass_strict_sub_265M"]] for r in rec["costs"]["by_J"]]))
    html="""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<style>
*{box-sizing:border-box}body{margin:0;color:var(--foreground,#243036);font-family:var(--font-sans,system-ui);font-size:13px;font-variant-numeric:tabular-nums}
main{width:100%;margin:0;max-width:980px}
header,.key,.metrics,.pair{display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap}
select{max-width:100%;font:inherit;background:var(--card,#fff);color:inherit;border:1px solid var(--border,#bfc9ce);padding:5px 8px;border-radius:var(--radius,6px)}
b{font-weight:600}.key{justify-content:flex-start;gap:8px 18px;font-size:12px}
.key span{display:inline-flex;align-items:center;gap:6px}
i{width:16px;height:3px;display:inline-block}small{font-size:11px;color:var(--muted-foreground,#606d72)}
.metrics{justify-content:flex-start;gap:5px 16px;margin:12px 0;padding:9px 0;border-block:1px solid var(--border,#d6dee1);font-size:12px}
svg{display:block;width:100%;height:230px;overflow:visible}
svg text{font:11px var(--font-sans,system-ui);fill:currentColor}svg .muted{fill:var(--muted-foreground,#5e7079)}
svg .line{stroke:var(--border,#c9d4db);stroke-width:1}
.pair{margin:2px 0 7px;font-size:12px}#summary{border-top:1px solid var(--border,#c9d4db);padding-top:9px;margin-bottom:8px}
#chart{position:relative}.item{white-space:nowrap}strong{font-weight:600}
@media(max-width:440px){header select{width:100%}.key{column-gap:12px}.metrics{column-gap:10px}}
</style></head>
<body><main>
<header><b>Projected score by loader batch size</b><select aria-label="Verified table" id="table"></select></header>
<div id="metrics" class="metrics"></div>
<div class="key"><span><i style="background:var(--chart-1,#15796d)"></i>#48 · 1.49×</span>
<span><i style="background:var(--chart-2,#3660b0)"></i>Neon #6 · 1.20×</span>
<span><i style="height:10px;background:var(--success,#68ae9b);opacity:.28"></i>230–265M target</span></div>
<div id="chart"><svg role="img" aria-label="Estimated scores in millions for the six batch sizes"></svg></div>
<div id="summary" class="pair"></div>
<small>Numerical checks passed on CPU. The official resource model gives Q and non-loader Toffolis. Loader counts and total scores are estimates.</small>
</main><script>
const data=__DATA__,select=document.getElementById('table'),svg=document.querySelector('svg');
data.forEach((v,i)=>select.add(new Option(v.name,i)));
let index=5;
const colors=['var(--chart-1,#15796d)','var(--chart-2,#3660b0)'];
const txt=(x,y,s,anchor='middle',attrs='')=>'<text x="'+x+'" y="'+y+'" text-anchor="'+anchor+'" '+attrs+'>'+s+'</text>';
const line=(x,y,X,Y,attrs)=>'<line x1="'+x+'" y1="'+y+'" x2="'+X+'" y2="'+Y+'" '+attrs+'/>';
function draw(){
 const d=data[select.selectedIndex],a=d.scores;
 document.getElementById('metrics').innerHTML=['<b>'+d.shape+'</b>','e₁ '+d.e1.toFixed(5)+' mHa','e₂ '+d.e2.toFixed(5)+' mHa','λ<sub>eff</sub> '+d.lam.toFixed(5),d.active+' active bits'].map(t=>'<span class="item">'+t+'</span>').join('');
 const width=Math.max(svg.clientWidth,250),height=230,lo=210,hi=Math.max(326,Math.max(...a.map(v=>v[3]))+15),x=i=>48+(width-75)*i/5,y=v=>8+190*(hi-v)/(hi-lo);
 let s='<rect x="36" width="'+(width-46)+'" y="'+y(265)+'" height="'+(y(230)-y(265))+'" fill="var(--success,#68ae9b)" opacity=".10"/>';
 for(let k=220;k<=hi-5;k+=20){if(Math.abs(k-312.4)<10)continue;s+=txt(29,y(k)+3,k+'M','end','class="muted"')+line(36,y(k),width-10,y(k),'class="line"');}
 s+=line(36,y(312.4),width-10,y(312.4),'stroke="currentColor" opacity=".55" stroke-dasharray="4 4"')+txt(39,y(312.4)-5,'Prior record 312.40M','start','class="muted"');
 s+=line(x(index),y(309),x(index),199,'stroke="currentColor" stroke-dasharray="2 4" opacity=".3"');
 for(let h=0;h<2;h++){
  let col=colors[h];s+='<polyline points="'+a.map((v,i)=>x(i)+','+y(v[3+h])).join(' ')+'" fill="none" stroke="'+col+'" stroke-width="2.25" stroke-linejoin="round"/>';
  a.forEach((v,i)=>{const u=v[3+h];s+='<circle cx="'+x(i)+'" cy="'+y(u)+'" r="'+(i===index?4.6:3)+'" fill="'+col+'"/>';
   if(i===index||width>485)s+=txt(x(i),y(u)+(h===0?-10:17),u.toFixed(i===index?2:1),'middle','style="fill:'+col+';font-weight:'+(i===index?700:500)+'"');
  });
 }
 a.forEach((v,i)=>{s+=txt(x(i),219,'J='+v[0],'middle',i===index?'style="font-weight:700"':'class="muted"');});
 svg.innerHTML=s;
 const r=a[index];document.getElementById('summary').innerHTML='<b>J = '+r[0]+' · '+r[1]+' qubits</b><span>'+r[2].toLocaleString('en-US')+' non-loader Toffolis</span><span>Below 265M at ≤ '+r[5].toLocaleString('en-US')+' CCX/pass</span>';
}
svg.addEventListener('pointermove',ev=>{const i=Math.min(5,Math.max(0,Math.round((ev.clientX-svg.getBoundingClientRect().left-48)*5/(svg.clientWidth-75))));if(index!==i){index=i;draw();}});
svg.addEventListener('pointerdown',ev=>{index=Math.min(5,Math.max(0,Math.round((ev.clientX-svg.getBoundingClientRect().left-48)*5/(svg.clientWidth-75))));draw()});
svg.setAttribute('tabindex','0');svg.addEventListener('keydown',e=>{if(e.key==='ArrowRight'||e.key==='ArrowLeft'){index=Math.min(5,Math.max(0,index+(e.key==='ArrowRight'?1:-1)));draw();e.preventDefault()}});
select.addEventListener('change',draw);new ResizeObserver(draw).observe(document.getElementById('chart'));draw();
</script></body></html>"""
    (base/"scores.html").write_text(html.replace("__DATA__",json.dumps(values,ensure_ascii=False)),encoding="utf-8")
if __name__=="__main__":
    build(json.loads((base/"readback.json").read_text()))

