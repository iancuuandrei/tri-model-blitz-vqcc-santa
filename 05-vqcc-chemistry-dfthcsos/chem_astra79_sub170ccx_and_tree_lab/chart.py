from common import *
import csv
rows=[]
for r in csv.DictReader(open('ccx_frontier.csv')):
    rows.append([int(r[n]) for n in ('A','J','active_bits','M16_source','M32_source','best_constructed')])
html="""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Measured follower CCX counts</title>
<style>
*{box-sizing:border-box}body{margin:0;color:var(--foreground,#26394b);font:14px/1.45 var(--font-sans,system-ui)}
header,.legend,.controls{display:flex;flex-wrap:wrap;align-items:center;gap:8px 14px}header{justify-content:space-between}
strong{font-size:15px}select{font:inherit;background:var(--card,#fafafa);color:inherit;border:1px solid var(--border,#bbb);border-radius:6px;padding:3px 5px}
.legend{margin-top:13px;font-size:12px}.legend span{display:inline-flex;align-items:center;gap:5px}
.marker{display:inline-block;width:16px;border-top:3px solid currentColor}.sub{color:var(--muted-foreground,#68798c);font-size:12px;margin:6px 0}
#plot{width:100%;height:230px;display:block;margin:4px 0 0}text{font-family:var(--font-sans,system-ui);font-size:11px;fill:currentColor}#readout{font-variant-numeric:tabular-nums;font-size:13px}
</style></head>
<body><header><strong>CCX per projected follower</strong><div class="controls">
<label>Rows <select id="a"><option value="1219">1,219</option><option value="1346" selected>1,346</option><option value="1473">1,473</option><option value="1840">1,840</option></select></label>
<label>J <select id="j"><option>5</option><option>6</option></select></label></div></header>
<div class="legend"><span><i class="marker" style="color:var(--chart-1,#348eaa)"></i>4+7 source</span><span><i class="marker" style="color:var(--chart-3,#ac6b25)"></i>5+6 source</span><span><i class="marker" style="color:var(--chart-2,#3c9964)"></i>Best found</span></div>
<svg id="plot" role="img" aria-label="Follower CCX versus active bits, with a threshold at 175"></svg>
<div id="readout"></div><p class="sub">Each point passed bidirectional circuit replay. Address orders can differ across points. Chemistry was not preserved by the projection.</p>
<script>
const grid=DATA;let a=document.getElementById('a'),j=document.getElementById('j'),s=document.getElementById('plot'),o=document.getElementById('readout');
const colors=['var(--chart-1,#348eaa)','var(--chart-3,#ac6b25)','var(--chart-2,#3c9964)'];
function draw(){
 let d=grid.filter(t=>t[0]==a.value&&t[1]==j.value),w=s.clientWidth,h=230,max=Math.ceil(Math.max(...d.map(t=>Math.max(t[3],t[4])))/50)*50;
 const x=i=>36+(w-56)*i/8,y=v=>190-(v-125)*171/(max-125);
 let html='';for(let v=200;v<=max;v+=max>400?100:50){
 html+='<path d="M32 '+y(v)+' H'+(w-12)+'" stroke="var(--border,#ddd)" stroke-width="1"/><text x="27" y="'+(y(v)+4)+'" text-anchor="end">'+v+'</text>';}
 html+='<path d="M32 '+y(175)+' H'+(w-12)+'" stroke="currentColor" stroke-opacity=".5" stroke-dasharray="4,4"/><text x="27" y="'+(y(175)+4)+'" text-anchor="end">175</text>';
 d.forEach((v,i)=>{html+='<text x="'+x(i)+'" y="205" text-anchor="middle">'+v[2]+'</text>'});
 html+='<text x="'+(w/2)+'" y="225" text-anchor="middle">Active bits per batch</text>';
 colors.forEach((c,k)=>{
 html+='<polyline stroke="'+c+'" stroke-width="'+(k==2?2.8:1.9)+'" stroke-linecap="round" fill="none" points="'+d.map((v,i)=>x(i)+','+y(v[k+3])).join(' ')+'"/>';
 d.forEach((v,i)=>{html+='<circle cx="'+x(i)+'" cy="'+y(v[k+3])+'" r="'+(k==2?3.5:2.6)+'" fill="'+c+'"/>'})});
 d.forEach((v,i)=>{html+='<rect x="'+(x(i)-(w-56)/16)+'" width="'+(w-56)/8+'" y="0" height="210" fill="transparent" data-num="'+i+'"/>'});
 s.innerHTML=html;function show(i){let v=d[i];o.textContent=v[2]+' bits   ·   4+7 costs '+v[3]+'   ·   5+6 costs '+v[4]+'   ·   Best found '+v[5]+' CCX'}
 s.querySelectorAll('rect').forEach(el=>{el.onpointerenter=el.onclick=()=>show(+el.dataset.num)});show(0)
}
a.onchange=j.onchange=draw;window.addEventListener('resize',draw);draw();
</script></body></html>"""
Path('frontier.html').write_text(html.replace('DATA',json.dumps(rows)),encoding='utf8')
