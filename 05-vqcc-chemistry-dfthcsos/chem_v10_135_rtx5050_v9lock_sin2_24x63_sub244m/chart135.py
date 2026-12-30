# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path
src=json.loads(Path('results.json').read_text())
data=[]
for i,(k,v) in enumerate(src['checkpoints'].items()):
    pts=[(z['j'],z['e2']) for z in v['trajectory']]
    data.append(dict(label=k.replace('_','/') if k!='D24_k2' else 'D24 locked',steps=220 if k=='D24_k2' else 240,pts=pts))
html="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<style>*{box-sizing:border-box}body{margin:0;color:var(--foreground,#505862);font:13px var(--font-sans,system-ui)}header{display:flex;align-items:baseline;gap:12px;flex-wrap:wrap}strong{font-size:15px}small{opacity:.76;font-size:12px}#legend{display:flex;gap:5px 16px;flex-wrap:wrap;margin:12px 0 4px}button{font:inherit;border:0;padding:3px 0;background:none;color:inherit;cursor:pointer}button:before{content:'';display:inline-block;width:15px;height:3px;background:var(--c);vertical-align:middle;margin-right:6px}button.off{opacity:.36}svg{width:100%;height:230px;display:block;touch-action:pan-y}svg text{font-size:11px;fill:currentColor}#value{font-size:12px;line-height:1.55;font-variant-numeric:tabular-nums;display:flex;gap:0 12px;flex-wrap:wrap;margin-top:3px}#value span{white-space:nowrap}#value b{color:var(--c);font-weight:600}</style>
<header><strong>Two-body error during locking</strong><small>Corrected e&#8322; in mHa</small></header><div id="legend"></div>
<svg id="plot" role="img" aria-label="Two-body error versus share of completed stages. The maximum permitted error is 20 millihartree."></svg>
<div id="value"></div>
<script>
const data=DATA, svg=document.querySelector('#plot'), legend=document.querySelector('#legend'),value=document.querySelector('#value');
const colors=['var(--chart-1,#3874ca)','var(--chart-2,#1e937a)','var(--chart-3,#cc7722)','var(--chart-4,#a663b0)'];
let share=1;
data.forEach((d,i)=>{const b=document.createElement('button');b.textContent=d.label;b.style.setProperty('--c',colors[i]);b.setAttribute('aria-pressed','true');b.onclick=()=>{d.hide=!d.hide;b.classList.toggle('off',d.hide);b.setAttribute('aria-pressed',!d.hide);draw()};legend.append(b)});
function draw(){
 const w=svg.clientWidth, a=30,b=w-14,x=t=>a+t*(b-a),m=Math.ceil(Math.max(...data.flatMap(d=>d.pts.map(p=>p[1])))/5)*5,y=t=>201-188*(t-10)/(m-10);
 let s='',read='<span>'+Math.round(share*100)+'% of stages</span>';
 for(let v=10;v<=m;v+=5){
 s+='<path stroke="currentColor" opacity="'+(v===20?.72:.13)+'" stroke-dasharray="'+(v===20?'5 4':'0')+'" d="M'+a+' '+y(v)+' H'+b+'"/><text x="0" y="'+(y(v)+4)+'">'+v+'</text>';
 if(v===20)s+='<text x="'+(b-2)+'" y="'+(y(v)-6)+'" text-anchor="end">20 mHa limit</text>'}
 for(let i=0;i<=4;i++)s+='<text text-anchor="middle" x="'+x(i/4)+'" y="221">'+(i*25)+'%</text>';
 s+='<path stroke="currentColor" opacity=".23" d="M'+x(share)+' 12 V201"/>';
 data.forEach((d,i)=>{if(d.hide)return;
 let t=d.steps*share,p=d.pts.reduce((a,b)=>Math.abs(a[0]-t)<Math.abs(b[0]-t)?a:b);
 s+='<polyline fill="none" stroke="'+colors[i]+'" stroke-width="2.25" points="'+d.pts.map(p=>x(p[0]/d.steps)+','+y(p[1])).join(' ')+'"/><circle fill="'+colors[i]+'" cx="'+x(p[0]/d.steps)+'" cy="'+y(p[1])+'" r="3.5"/>';
 read+='<span style="--c:'+colors[i]+'"><b>'+d.label+'</b> '+p[1].toFixed(3)+'</span>'});
 svg.innerHTML=s;value.innerHTML=read}
svg.onpointermove=e=>{share=Math.min(1,Math.max(0,(e.clientX-svg.getBoundingClientRect().left-30)/(svg.clientWidth-44)));draw()};
svg.onpointerleave=()=>{share=1;draw()};new ResizeObserver(draw).observe(svg);draw();
</script></html>"""
Path('trajectory.html').write_text(html.replace('DATA',json.dumps(data)),encoding='utf-8')


