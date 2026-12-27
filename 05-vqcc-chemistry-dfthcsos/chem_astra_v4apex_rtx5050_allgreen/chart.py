# SPDX-License-Identifier: Apache-2.0
"""Small, self-contained view of the measured error budget."""
from pathlib import Path
import json
HERE=Path(__file__).resolve().parent
def read(p): return json.loads(p.read_text())
def main():
    data=read(HERE/'readback.json')
    bars=[]
    for name in ('B28','B26','R10'):
        d=data['stages'].get(f'runs/{name}/endgame')
        if not d: continue
        shape=d['report']['shape']
        label='/'.join(map(str,shape))
        x=d['report']['best']
        def add(text,rec):
            a=rec["official"]
            bars.append(dict(label=text,ok=rec["passes_chemistry"],e1=round(1000*a["error_1"],4),e2=round(1000*a["error_2"],4)))
        if name!='B28': add(label+' · fitted',x)
        if name=='B28':
            for suffix,note in (('j5_rank426','426 active'),('aggressive_prune','LSB pruning'),('j5_relock','J = 5 refit')):
                key=f'submission_28_63_24_{suffix}.npz'
                if key in data["released"]: add(label+' · '+note,data["released"][key])
                if suffix=='j5_rank426': add(label+' · tight',x)
    doc="""<!DOCTYPE html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<style>
*{box-sizing:border-box}body{margin:0;color:var(--foreground,#30333a);font:13px/1.35 var(--font-sans,system-ui)}
.legend{display:flex;gap:14px;min-height:28px;align-items:center;flex-wrap:wrap;font-size:12px;color:var(--muted-foreground,#666)}
.legend span{display:inline-flex;align-items:center;gap:5px}.dot{width:9px;height:9px;border-radius:50%;display:inline-block}
.e1{background:var(--chart-1,#3775d3)}.e2{background:var(--chart-2,#0e9783)}
.line{height:13px;border-left:2px dashed var(--foreground,#222)}
article{display:grid;grid-template-columns:172px 1fr 54px;gap:9px;align-items:center;padding:9px 0;border-bottom:1px solid var(--border,#bbb)}
section{position:relative;display:grid;gap:4px;padding:2px 0;background-image:repeating-linear-gradient(to right,var(--border,#bbb) 0px,transparent 1px,transparent 21.73913%)}
section:after{content:'';position:absolute;left:86.95652%;top:-1px;bottom:-1px;border-left:1.6px dashed var(--foreground,#333)}
.bar{height:10px;border-radius:0 2px 2px 0}.name{font-weight:550;font-size:12px}.num{font:12px/1.3 var(--font-mono,monospace);text-align:right}
small{display:block;color:var(--muted-foreground,#666);font-size:11px;font-weight:400;padding-top:2px}
.axis{margin-left:181px;margin-right:63px;height:23px;position:relative;font-size:11px;color:var(--muted-foreground,#666)}
.axis span{position:absolute;top:3px;transform:translateX(-20%)}
@media(max-width:540px){article{grid-template-columns:1fr 54px;gap:4px}.name{grid-column:span 2}.axis{margin-left:0;margin-right:58px}.legend{gap:9px}small{display:inline;padding-left:9px}}
</style><body>
<div class="legend"><span><i class="dot e1"></i>One-body</span><span><i class="dot e2"></i>Two-body</span><span><i class="line"></i>20 mHa limit</span></div>
<main id="measurements"></main><div class="axis"><span style="left:0">0</span><span style="left:21.73913%">5</span><span style="left:43.47826%">10</span><span style="left:65.21739%">15</span><span style="left:86.95652%">20</span></div>
<script>
const values=__DATA__;
for(const row of values){
 let el=document.createElement("article");
 el.innerHTML='<div class="name">'+row.label+'<small>'+(row.ok?'Pass':'Miss')+'</small></div><section>'+['e1','e2'].map(k=>'<div class="bar '+k+'" title="'+row[k].toFixed(4)+' mHa" style="width:'+row[k]*100/23+'%"></div>').join('')+'</section><div class="num">'+row.e1.toFixed(3)+'<br>'+row.e2.toFixed(3)+'</div>';
 document.getElementById('measurements').appendChild(el)
}
</script></body></html>"""
    (HERE/"measurements.html").write_text(doc.replace('__DATA__',json.dumps(bars)),encoding="utf-8")
if __name__=="__main__": main()
