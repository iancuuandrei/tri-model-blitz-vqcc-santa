# SPDX-License-Identifier: Apache-2.0
"""Create a self-contained rank heatmap using the confirmed exports only."""
from common import *
def main():
    exports=json.loads(Path('results.json').read_text())['exports']
    rows={}
    for name,value in exports.items():
        rank=value['ranks']['M16']
        key=(value['reduced_transition_count'],value['deep_transition_count'],len(value['terminal']))
        merit=(sum(rank),value['metrics']['lambda_eff'])
        if key not in rows or merit<rows[key][0]:
            rows[key]=(merit,name,value)
    html="""<!doctype html><html lang="en"><head><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1"><title>Replayed transition ranks</title>
    <style>
    *{box-sizing:border-box}body{margin:0;font:13px var(--font-sans,system-ui);color:var(--foreground,CanvasText)}
    .flex{display:flex;gap:12px 16px;flex-wrap:wrap;align-items:center;margin-bottom:12px}
    .flex span{display:flex;align-items:center;gap:5px;font-size:12px}
    i{display:inline-block;width:11px;height:11px;border-radius:3px}
    section{overflow-x:auto}table{width:100%;border-spacing:3px 4px;table-layout:fixed;min-width:495px}
    td,th{text-align:center;padding:5px 0;font:12px var(--font-mono,monospace);border-radius:3px}
    th{font-weight:500;opacity:.8}th:first-child{width:64px;text-align:left}th:last-child{width:55px}
    tr:hover th{opacity:1}.normal{background:color-mix(in srgb,var(--foreground,CanvasText) 5%,transparent)}
    .light{background:color-mix(in srgb,var(--chart-1,steelblue) 23%,transparent)}
    .deep{background:color-mix(in srgb,var(--chart-2,seagreen) 45%,transparent);font-weight:700}
    .term{background:color-mix(in srgb,var(--chart-3,coral) 55%,transparent);font-weight:700}
    .note{font-size:12px;line-height:1.55;opacity:.8;margin:8px 0 0}
    </style></head><body><div class="flex"><strong>Replayed M16 ranks</strong>
    <span><i class="light"></i>22–29</span><span><i class="deep"></i>20 or below</span>
    <span><i class="term"></i>16 with omitted masks</span></div>
    <section><table><thead><tr><th>Table</th>""" + ''.join('<th>'+str(j)+'</th>' for j in range(1,15)) + '<th>Deep</th></tr></thead><tbody>'
    for (n,d,tt),(_,name,item) in sorted(rows.items()):
        tree=item['ranks']['M16']
        lab=f'F{n}'+(' L12' if tt else '')
        html+=f'<tr title="{name}"><th>{lab}</th>'
        for j,rk in enumerate(tree[1:],1):
            style='term' if j in item['terminal'] else 'deep' if rk<=20 else 'light' if rk<30 else 'normal'
            html+=f'<td class="{style}">{rk}</td>'
        html+=f'<th>{d}</th></tr>'
    html+='''</tbody></table></section><p class="note">Columns show batches B1–B14. F counts ranks below 30. L12 marks zero coefficients for masks 9, 11 and 13. One example per count and depth combination. Physical gate counts remain unmeasured.</p></body></html>'''
    Path('ranks.html').write_text(html,encoding='utf-8')
if __name__=='__main__':main()
