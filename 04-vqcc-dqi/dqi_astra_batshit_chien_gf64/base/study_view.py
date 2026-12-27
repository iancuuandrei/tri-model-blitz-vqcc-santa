# SPDX-License-Identifier: Apache-2.0
"""Render the signed stage comparison and the independent width control."""
from pathlib import Path
from html import escape
import json,csv
R=Path(__file__).resolve().parent
def read(n):return json.loads((R/n).read_text())
def main():
    g=read('gap.json')
    ref=read('receipts/combined/sweep.json')
    rows=list(csv.DictReader((R/'stage_diff.csv').open()))
    table=[]
    names=['Extraction + end node','Synthesis','Converter','Chien scan','Unassigned to a stage']
    for i,r in enumerate(rows[:-1]):
        d=float(r['difference'])
        width=abs(d)/11000*72
        color='var(--chart-1,#348eab)' if d>0 else 'var(--chart-2,#de9c42)'
        if i==4:color='var(--muted-foreground,#929393)'
        x=25-width if d<0 else 25
        table.append(f'<div class="row"><span>{names[i]}</span><div class="bar"><i style="left:{x:.4f}%;width:{width:.4f}%;background:{color}"></i></div><b>{d:+,.2f}</b></div>')
    text=''.join(table)
    w=ref['mean_T']*(1-(889/900)**2)
    c=read('stack/ablation/plan.json')['stats']['total_savings']
    q=read('receipts/combined900/sweep.json') if (R/'receipts/combined900/sweep.json').exists() else None
    if q:c=ref['mean_T']-q['mean_T']
    width=100*c/w
    s=f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><style>
    *{{box-sizing:border-box}}body{{margin:0;color:var(--foreground,#31363d);font:14px/1.45 var(--font-sans,system-ui)}}h2{{margin:0 0 5px;font-weight:650;font-size:16px}}p{{margin:0 0 13px;color:var(--muted-foreground,#68757f);font-size:13px}}.row{{display:grid;grid-template-columns:27% 1fr 94px;gap:12px;align-items:center;font-size:13px;min-height:36px}}.bar{{height:36px;position:relative}}.bar:before{{content:"";position:absolute;top:0;bottom:0;left:25%;border-left:1px solid var(--border,#b1b8c2)}}i{{position:absolute;top:11px;height:14px;border-radius:2px;min-width:1px}}b,strong{{font-variant-numeric:tabular-nums}}.row b{{text-align:right;font-weight:550}}.sum{{border-top:1px solid var(--border,#bac5ce);margin:3px 0 13px;padding-top:8px;display:flex;justify-content:space-between}}.track{{position:relative;height:14px;background:var(--secondary,#e0e9ef);border-radius:3px;overflow:hidden}}.track i{{top:0;left:0;height:100%;background:var(--chart-1,#348eab)}}.legend{{font-size:13px;display:flex;justify-content:space-between;margin:9px 0 5px;gap:8px}}section{{margin-top:19px}}@media(max-width:470px){{.row{{grid-template-columns:32% 1fr 73px;font-size:12px;gap:5px}}.legend{{font-size:12px}}}}
    </style></head><body>
    <h2>Reconciling the 17,392.28-Toffoli gap</h2>
    <p>Parent at 889 qubits minus the published M28 stage figures. A bar on the left means the parent costs less. Stage boundaries are approximate.</p>
    {text}
    <div class="sum"><strong>Parent minus V23</strong><strong>+17,392.28</strong></div>
    <p>The four M28 figures sum to 316,654.39. V23 averaged 315,398.49. The supplied sources do not allocate the remaining 1,255.90 by stage.</p>
    <section><h2>How much the 11 extra qubits saved</h2>
    <div class="legend"><span>Toffolis saved <b>{c:,.2f}</b></span><span>Break-even <b>{w:,.2f}</b></span></div>
    <div class="track" role="img" aria-label="{c:,.2f} charged gates saved, {w:.2f} charged gates needed to break even"><i style="width:{width:.3f}%"></i></div>
    <p style="margin:8px 0 0">The combined 900-qubit build achieved {width:.1f}% of the reduction needed to offset the increase in Q². Both means use three official draws per circuit.</p></section>
    </body></html>"""
    (R/'comparison.html').write_text(s,encoding='utf-8')
if __name__=='__main__':main()

