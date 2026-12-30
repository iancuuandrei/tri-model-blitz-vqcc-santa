# SPDX-License-Identifier: Apache-2.0
"""Compact comparison. Only the arithmetic uses the hypothetical 185 CCX."""
from pathlib import Path
import math,csv,json
root=Path(__file__).parent
records=list(csv.DictReader((root/'releases.csv').open()))
rows=[dict(shape=r['shape'],n=int(r['followers']),e1=round(float(r['e1_mHa']),5),
        e2=round(float(r['e2_mHa']),5),lam=float(r['lambda_eff']),q=int(r['Q']),t=int(r['T_nl']),
        other=int(r['replayed_ordinary_ccx']),max250=float(r['ordinary_mean_cap_250']),
        max244=float(r['ordinary_mean_cap_243.73'])) for r in records if r['replayed_ordinary_ccx'] and r['strict']=='True']
rows.sort(key=lambda r:r['n'],reverse=True)
page="""<!doctype html><html lang="en"><meta charset="utf-8"><title>Measured chemistry and hypothetical cost</title>
<style>
*{box-sizing:border-box}body{margin:0;color:var(--foreground,#222);font:13px var(--font-sans,sans-serif);font-variant-numeric:tabular-nums}
.led{font-size:14px;font-weight:600;margin:0 0 6px}label,small{display:block;color:var(--muted-foreground,#777);line-height:1.55;font-size:12px}
#key{display:flex;gap:14px;align-items:center;margin:8px 0 5px}i{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:5px}
.a{color:var(--chart-1,#258EC4)}.b{color:var(--chart-2,#de8723)}
.grid{display:grid;grid-template-columns:125px 1fr 74px;gap:8px;align-items:center;min-height:44px}
.grid em{font-size:11px;font-style:normal;color:var(--muted-foreground,#777);display:block}
strong{text-align:right;font-size:13px}
.track{height:30px;position:relative;background:var(--secondary,#eee);border-radius:4px}
.track .bar{position:absolute;height:8px;border-radius:2px;left:0;background:currentColor}
.track .a{top:5px}.track .b{bottom:5px}.track .c{top:10px;height:10px;color:var(--chart-3,#26826e)}
.limit{position:absolute;height:100%;border-left:1.5px dashed var(--foreground,#222);opacity:.85}
.val{font-size:12px;text-align:right;font-weight:600;line-height:1.35}
hr{border:none;border-top:1px solid var(--border,#bbb);margin:13px 0}
input{display:block;width:100%;accent-color:var(--chart-3,#26826e);margin:6px 0 12px}
#price{color:var(--foreground,#222);font-size:15px}
@media(max-width:440px){.grid{grid-template-columns:94px 1fr 65px;gap:5px}strong{font-size:12px}}
</style>
<body><p class="led">Verified errors on strict releases</p>
<div id="key"><span class="a"><i style="background:currentColor"></i>One-body</span><span class="b"><i style="background:currentColor"></i>Two-body</span><small>mHa · 20.00 limit</small></div>
<div id="chem"></div>
<hr><p class="led">Projected score as the assumed 4+7 cost changes</p>
<label for="range">Each follower costs <b id="price"></b> CCX per pass. The measured ordinary batches stay fixed.</label>
<input id="range" min="150" max="215" step="1" value="185" type="range">
<div id="scores"></div>
<small>Score axis runs from 230M to 270M. The dashed lines mark 243.73M and 250M. No 4+7 circuit score was measured.</small>
<script>
const data=DATA;
function title(z){return '<div><b>'+z.n+' followers</b><em>'+z.shape+'</em></div>'}
function marker(p){return '<div class="limit" style="left:'+p+'%"></div>'}
function bar(p,c){return '<div class="bar '+c+'" style="width:'+Math.min(100,Math.max(0,p))+'%"></div>'}
document.getElementById('chem').innerHTML=data.map(z=>'<div class="grid">'+title(z)+'<div class="track">'+bar((z.e1-18)*40,'a')+bar((z.e2-18)*40,'b')+marker(80)+'</div><div class="val"><div class="a">'+z.e1.toFixed(3)+'</div><div class="b">'+z.e2.toFixed(3)+'</div></div></div>').join('')+'<small>Error axis spans 18 to 20.5 mHa. The dashed line marks 20 mHa.</small>';
const input=document.getElementById('range');
function update(){
 const cost=Number(input.value);
 document.getElementById('price').textContent=cost;
 document.getElementById('scores').innerHTML=data.map(z=>{
 const s=z.lam*z.q*(z.t+2*(z.other+z.n*cost))/1e6;
 return '<div class="grid">'+title(z)+'<div class="track">'+bar((s-230)*2.5,'c')+marker(13.73*2.5)+marker(50)+'</div><strong>'+s.toFixed(2)+'M</strong></div>'}).join('')
}
input.addEventListener('input',update);update();
</script></body></html>"""
(root/'comparison.html').write_text(page.replace('const data=DATA;','const data='+json.dumps(rows)+';'),encoding='utf-8')
