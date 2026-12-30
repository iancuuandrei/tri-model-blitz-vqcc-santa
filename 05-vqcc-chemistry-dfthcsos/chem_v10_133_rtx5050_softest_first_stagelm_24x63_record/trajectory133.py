# SPDX-License-Identifier: Apache-2.0
from common import *
d=json.loads(Path('results.json').read_text())
traces=d['verified']['trajectories']
curves=[]
for i,(k,name) in enumerate([('B1_k3','#132 B1'),('B1_k3','#133 B1'),('D24_k2','24/63/24 k2'),('D34_k3','24/63/24 k3')]):
    old=i==0
    data=d['baseline132']['trajectory'] if old else traces.get(k,[])
    if not data:continue
    n=json.loads(Path('waves',k+'.json').read_text())['free']
    start=d['verified']['waves']['checks'][k]['official']
    points=[[0,0,start['error_1']*1000,start['error_2']*1000,0]]
    points.extend([[v['stage'],100*v['locked']/n,v['e1'],v['e2'],v['locked']] for v in data if 'e1' in v])
    curves.append(dict(label=name,points=points))
page="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>FeMoCo locking trajectories</title>
<style>
*{box-sizing:border-box}body{margin:0;font:14px var(--font-sans,system-ui);color:var(--foreground,#202a3a)}
header,section,nav,footer{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
header{justify-content:space-between;margin:0 0 10px}strong{font-size:15px}
button{color:inherit;background:transparent;border:1px solid var(--border,#bec5cc);border-radius:8px;padding:5px 9px;font:inherit;cursor:pointer}
button[aria-pressed=true]{color:var(--primary-foreground,white);background:var(--primary,#25394f)}
section span{font-size:12px;white-space:nowrap}i{display:inline-block;width:16px;height:3px;vertical-align:middle;margin-right:5px}
canvas{display:block;width:100%;height:265px;touch-action:pan-y}#values{font:12px var(--font-mono,monospace);min-height:20px;margin:6px 0}
footer{color:var(--muted-foreground,#78818b);font-size:12px;line-height:1.45} @media(max-width:500px){button{padding:5px 8px}#values{min-height:34px}}
</style><body><header><strong>Physical error during locking · mHa</strong><nav><button id="a" aria-pressed="false">e₁</button><button id="b" aria-pressed="true">e₂</button><button id="early" aria-pressed="false">0–90%</button><button id="tail" aria-pressed="false">90–100%</button></nav></header>
<section id="labels"></section>
<canvas id="canvas" aria-label="Measured errors against the percentage of free two-body prefix angles locked" role="img"></canvas>
<div id="values"></div><footer>Dots mark measurements before final W refitting and one-body discretization. The dashed line marks 20 mHa. Select a dot to read its exact stage and locked count.</footer>
<script>
const data=DATA,el=s=>document.getElementById(s),c=el('canvas'),g=c.getContext('2d');
const css=getComputedStyle(document.documentElement),get=(n,f)=>css.getPropertyValue('--'+n).trim()||f;
const fg=get('foreground','#293749'),grid=get('border','#c8cbd0'),colors=['#89919e','#d5682e','#168a78','#687be0'];
let m=3,early=false,tail=false,pts=[],pick=null;
data.forEach((v,i)=>{const s=document.createElement('span');s.innerHTML='<i style="background:'+colors[i]+'"></i>'+v.label;el('labels').appendChild(s)});
function draw(){
 const w=c.clientWidth,h=265,dpr=devicePixelRatio||1;
 c.width=w*dpr;c.height=h*dpr;g.setTransform(dpr,0,0,dpr,0,0);pts=[];
 const left=39,right=w-19,top=14,end=230,minx=tail?90:0,maxx=early?90:100;
 const ymax=early?40:Math.max(40,Math.ceil(Math.max(...data.flatMap(d=>d.points.map(x=>x[m])))/40)*40);
 const X=x=>left+(right-left)*(x-minx)/(maxx-minx),Y=y=>end-(end-top)*y/ymax;
 function line(x,y,u,v,col,width=1){g.strokeStyle=col;g.lineWidth=width;g.beginPath();g.moveTo(x,y);g.lineTo(u,v);g.stroke()}
 g.fillStyle=fg;g.font='11px system-ui';g.textAlign='right';g.textBaseline='middle';
 for(let j=0;j<=4;j++){let v=ymax*j/4;line(left,Y(v),right,Y(v),grid);g.fillText(String(v),left-7,Y(v))}
 g.textAlign='center';
 for(let j=0;j<=(early?3:5);j++){let v=minx+(maxx-minx)*j/(early?3:5);g.fillText(v+'%',X(v),243)}
 g.fillText('Free prefix locked',w/2,259);
 g.setLineDash([4,4]);line(left,Y(20),right,Y(20),fg);g.setLineDash([]);
 g.save();g.beginPath();g.rect(left-4,top-5,right-left+9,end-top+10);g.clip();
 data.forEach((d,i)=>{let prev;
 d.points.forEach(p=>{let x=X(p[1]),y=Y(p[m]);if(prev)line(...prev,x,y,colors[i],2);prev=[x,y];
 if(p[1]<minx||p[1]>maxx)return;pts.push({x,y,p,i});g.fillStyle=colors[i];g.beginPath();g.arc(x,y,p===pick?5:3,0,7);g.fill()})});g.restore()
}
function select(e){const r=c.getBoundingClientRect(),x=e.clientX-r.left,y=e.clientY-r.top,dist=t=>Math.hypot(t.x-x,t.y-y),t=pts.reduce((a,b)=>dist(a)<dist(b)?a:b);pick=t.p;
 el('values').textContent=data[t.i].label+' · Stage '+pick[0]+' · '+pick[4].toLocaleString('en-US')+' locked · '+pick[m].toFixed(4)+' mHa';draw()}
function change(v){m=v;pick=null;el('values').textContent='';el('a').setAttribute('aria-pressed',m===2);el('b').setAttribute('aria-pressed',m===3);el('early').setAttribute('aria-pressed',early);el('tail').setAttribute('aria-pressed',tail);draw()}
el('a').onclick=()=>change(2);el('b').onclick=()=>change(3);el('early').onclick=()=>{tail=false;early=!early;change(m)};el('tail').onclick=()=>{early=false;tail=!tail;change(m)};c.onpointermove=select;c.onclick=select;new ResizeObserver(draw).observe(c);draw()
</script></body></html>"""
Path('trajectory.html').write_text(page.replace('DATA',json.dumps(curves)),encoding='utf-8')
