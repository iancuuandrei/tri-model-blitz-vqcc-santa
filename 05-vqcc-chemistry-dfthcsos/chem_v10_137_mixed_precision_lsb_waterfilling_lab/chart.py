# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import json
W=Path(__file__).resolve().parent
r=json.loads((W/'results.json').read_text())
d=r['compiler'];chem=r['chemistry']
def bars(data,limit,maximum,unit):
    res=''
    for label,v in data:
        res+=f'<div class="row"><span>{label}</span><div class="rail"><i style="width:{v/maximum*100:.3f}%"></i><b style="left:{limit/maximum*100:.3f}%"></b></div><strong>{v:,.1f}</strong></div>'
    return '<div class="bars">'+res+'</div>'
source=[('Continuous',chem['24_source']['e2_mHa'])]+[(title,chem['24_hybrid_'+tag]['e2_mHa']) for tag,title in [('uniform','Uniform 7'),('cons','385 bits'),('aggr','335 bits'),('batch200','200 bits')]]
circuit=[(title,d['1588_'+tag]['observed_mean_one_way_pass']) for tag,title in [('cons','385 bits'),('aggr','335 bits'),('water200','200 bits')]]
css="""<style>
body{font-size:13px;font-variant-numeric:tabular-nums}section{margin:0 0 18px}h3{font-size:14px;margin:0 0 3px}p{margin:4px 0 9px;color:var(--muted-foreground);font-size:12px}.row{display:grid;grid-template-columns:90px minmax(0,1fr) 65px;align-items:center;height:25px;gap:8px}.rail{height:11px;background:var(--secondary);border-radius:2px;position:relative}.rail i,.rail b{position:absolute;display:block;left:0;top:0;height:100%;background:var(--chart-1);border-radius:2px}.rail b{width:2px;top:-3px;height:17px;background:var(--destructive)}strong{text-align:right;font-size:12px}section+section i{background:var(--chart-2)!important}em{color:var(--destructive);font-style:normal;font-weight:600}small{color:var(--muted-foreground);font-size:11px}
</style>"""
s='<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'+css+'</head><body>'
s+='<section><h3>Verified loader cost · 1,588 addresses</h3><p>Observed CCX per pass over 64 shots in each direction · <em>Target 2,840</em></p>'+bars(circuit,2840,4500,'CCX')+'</section>'
s+='<section><h3>Raw two-body error · 24/63/24 hybrid tree</h3><p>mHa after rounding and refitting · <em>Limit 20</em></p>'+bars(source,20,max(v for _,v in source)*1.03,'mHa')+'</section>'
s+='<small>Bit totals count independent XOR columns across 15 batches. Circuit costs use synthetic tables. Chemistry uses the actual seed and fitted tables.</small></body></html>'
(W/'comparison.html').write_text(s,encoding='utf-8')

