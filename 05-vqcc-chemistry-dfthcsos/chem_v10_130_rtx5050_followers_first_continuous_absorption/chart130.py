# SPDX-License-Identifier: Apache-2.0
from common import *
d=json.loads(Path('receipts/raw_waves.json').read_text())['checks']
cases=['C5a','C5b','C6a','C6b']
series={k:[round(1000*d[f'{k}_k{i}']['official']['error_2'],3) for i in range(8) if f'{k}_k{i}' in d] for k in cases}
page="""<!doctype html><html lang="ro"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>FeMoCo 130 · Perechi succesive</title>
<style>
*{box-sizing:border-box}body{margin:0;color:var(--foreground,#24324c);font:14px var(--font-sans,system-ui)}
svg{width:100%;height:265px;display:block;overflow:visible}
p{margin:5px 0 10px;color:var(--muted-foreground,#788092);font-size:12px}
.key{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:7px}
button{color:inherit;text-align:left;background:transparent;border:0;padding:2px 0;font:inherit;cursor:pointer;font-size:12px}
button[aria-pressed=false]{opacity:.42}
i{display:inline-block;width:10px;height:10px;margin-right:5px;border-radius:3px}
#reading{font:12px var(--font-mono,monospace);min-height:32px;margin-top:8px;line-height:1.55}
text{fill:currentColor;font:11px var(--font-sans,system-ui)}
</style>
<body><strong>Eroarea e₂ după fiecare pereche blocată</strong>
<p>mHa · verificare pe FCIDUMP · k = numărul de followers</p>
<div class="key"></div><svg id="plot" role="img" aria-label="Toate cele patru curbe de eroare depășesc 21 mHa la patru sau cinci perechi."></svg>
<div id="reading" aria-live="polite"></div>
<script>
const data=SERIES_DATA;
const keys=Object.keys(data),colors=['#16877c','#d78130','#6287da','#b166a6'],labels=['15/95/29 · r16 L12','15/95/29 · r12 L12','24/63/24 · r16 L12','24/63/24 · r16 L10'];
const svg=document.getElementById('plot'),legend=document.querySelector('.key'),visible=keys.map(()=>true);
let selected=4;
keys.forEach((s,i)=>{const a=document.createElement('button');a.innerHTML='<i style="background:'+colors[i]+'"></i>'+s+' '+labels[i];a.setAttribute('aria-pressed','true');a.onclick=()=>{visible[i]=!visible[i];a.setAttribute('aria-pressed',String(visible[i]));render()};legend.append(a)});
function render(){
let w=svg.clientWidth;const X=i=>31+(w-49)*i/5,Y=v=>228-214*(v-11)/19;
let markup='',line=(x,y,x2,y2,c,extra='')=>markup+='<line x1="'+x+'" y1="'+y+'" x2="'+x2+'" y2="'+y2+'" stroke="'+c+'" '+extra+'/>',text=(x,y,t,align='end')=>markup+='<text x="'+x+'" y="'+y+'" text-anchor="'+align+'">'+t+'</text>';
for(let v of [12,16,20,24,28]){line(31,Y(v),w-18,Y(v),'currentColor','opacity=".13"');text(24,Y(v)+4,v)}
for(let i=0;i<6;i++)text(X(i),250,'k'+i,'middle');
line(31,Y(21),w-18,Y(21),'currentColor','stroke-dasharray="4 4" opacity=".6"');
text(33,Y(21)-6,'Oprire peste 21','start');
line(X(selected),10,X(selected),228,'currentColor','opacity=".27"');
let read=['k'+selected];
keys.forEach((s,i)=>{if(!visible[i])return;let a=data[s];a.forEach((v,j)=>{if(j)line(X(j-1),Y(a[j-1]),X(j),Y(v),colors[i],'stroke-width="2.6"');markup+='<circle cx="'+X(j)+'" cy="'+Y(v)+'" r="'+(selected===j?5:3.3)+'" fill="'+colors[i]+'"><title>'+s+' '+v.toFixed(3)+'</title></circle>'});read.push(s+' '+(a[selected]?.toFixed(3)??'—'))});
svg.innerHTML=markup;document.getElementById('reading').textContent=read.join('   ·   ');
}
svg.onpointermove=e=>{let k=Math.round((e.clientX-svg.getBoundingClientRect().left-31)*5/(svg.clientWidth-49));k=Math.max(0,Math.min(5,k));if(selected!==k){selected=k;render()}};
new ResizeObserver(render).observe(svg);render()
</script></body></html>"""
Path('curves.html').write_text(page.replace('SERIES_DATA',json.dumps(series)),encoding='utf8')

