# SPDX-License-Identifier: Apache-2.0
"""Compact comparison of independent table receipts."""
import json,html
from pathlib import Path
r=json.loads(Path('RESULTS.json').read_text())
x=r['VERIFIED']
w=x['best_submission']
def tag(z):return f'{z:.3f}' if z<=20 else f'{z:.2f}'
def bar(v,style):
    return '<span class="meter"><i class="'+style+'" style="width:'+str(round(float(v)/maximum*100,4))+'%"></i><b style="left:'+str(2000/maximum)+'%"></b></span>'
def row(label,z):
    return '<div class="row"><strong>'+html.escape(label)+'</strong><div>'+bar(z['e1_mHa'],'one')+bar(z['e2_mHa'],'two')+'</div><span>'+tag(z['e1_mHa'])+'</span><span>'+tag(z['e2_mHa'])+'</span></div>'
chosen=[t for t in x['stage2'] if t['name'] not in ['A1_12','A2_12']]
maximum=max(25,max(max(t['table']['e1_mHa'],t['table']['e2_mHa']) for t in chosen)*1.02)
def label(t):
    if t['name']=='M1_14':return 'Mixed · 14'
    return ('Plant' if t['planted'] else 'Free')+' '+str(30-max(t['widths']))+' · '+str(t['nf'])
body=row('Export',w)+''.join(row(label(t),t['table']) for t in sorted(chosen,key=lambda v:v['table']['e2_mHa']))
s="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><style>
*{box-sizing:border-box}body{margin:0;color:var(--foreground,#26292d);font:13px/1.35 var(--font-sans,system-ui)}.row{display:grid;align-items:center;gap:12px;grid-template-columns:108px 1fr 54px 54px;min-height:37px;border-bottom:1px solid var(--border,#bbb7);font-variant-numeric:tabular-nums}.row>span{text-align:right;font-family:var(--font-mono,monospace)}.row>strong{font-weight:550}.row>div{display:grid;gap:3px}.meter{position:relative;display:block;height:6px;border-radius:2px;background:var(--secondary,#8f96a522)}i,b{position:absolute;height:100%;display:block;left:0;border-radius:2px}b{background:var(--foreground,#293340);width:1px;height:9px;top:-1px}.one{background:var(--chart-1,#3776bd)}.two{background:var(--chart-2,#db7c34)}.head{font-size:12px;font-weight:600}.head>span:nth-last-child(2){color:var(--chart-1,#3776bd)}.head>span:last-child{color:var(--chart-2,#db7c34)}p{margin:9px 0 0;color:var(--muted-foreground,#666);font-size:12px}@media(max-width:470px){.row{gap:7px;grid-template-columns:83px 1fr 45px 45px;font-size:11px}}
</style><main><div class="row head"><strong>Final table</strong><div>Error in mHa</div><span>e₁</span><span>e₂</span></div>"""+body+"""<p>The vertical mark is the 20 mHa limit. The export passes both gates. Its exact two-body result is """+f"{w['e2_mHa']:.6f}"+""" mHa. Each row shows the parity mode and m, followed by the follower count. Mixed uses m = 20, 18 and 16.</p></main></html>"""
Path('comparison.html').write_text(s,encoding='utf8')

