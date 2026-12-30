# SPDX-License-Identifier: Apache-2.0
"""Compact direct-label raw replay figure generated only from passing receipts."""
import json,html
from pathlib import Path
src=json.loads(Path('results.json').read_text())
rows=[r for r in src['raw'] if r['chemistry_pass']]
rows.sort(key=lambda r:(r['imported'],r['name'].startswith('flex_margin'),sum(m<30 for m in r['ranks']),r['name']))
s="""<!doctype html><html lang="en"><meta charset="utf-8"><title>Passing angle tables</title>
<style>
*{box-sizing:border-box}body{margin:0;font:13px/1.45 var(--font-sans);color:var(--foreground);font-variant-numeric:tabular-nums}
.a{color:var(--chart-1)}.b{color:var(--chart-2)}.key{display:flex;align-items:center;justify-content:space-between;font-size:12px;margin:2px 0 8px;gap:4px;flex-wrap:wrap}
.line{display:grid;grid-template-columns: minmax(185px,2fr) minmax(116px,2.4fr) 64px 64px;gap:10px;align-items:center;border-bottom:1px solid var(--border);min-height:31px}
.line.h{font-weight:550;font-size:12px;min-height:28px}.group{font-weight:550;font-size:12px;margin-top:11px;color:var(--muted-foreground)}.name{font:12px var(--font-mono);overflow-wrap:anywhere}
.track{position:relative;height:30px;border-right:1px solid var(--foreground);background:repeating-linear-gradient(90deg, var(--border) 0 1px, transparent 1px 33.333%)}i{position:absolute;width:7px;height:7px;transform:translate(-50%,-50%);background:currentColor;border-radius:50%;top:36%}i.b{top:68%;border-radius:1px}
.num{text-align:right}.axis{display:flex;justify-content:space-between;font-size:11px;color:var(--muted-foreground)}
@media(max-width:510px){.line{grid-template-columns:1fr 53px 53px;gap:6px;min-height:34px}.name{font-size:11px}.track,.axis{display:none}.key{font-size:11px}.num{font-size:12px}}
</style><body>
<div class="key"><strong>Passing raw FCIDUMP tables · mHa</strong><span>Both errors ≤ 20.0</span></div>
<div class="line h"><div>Table</div><div class="axis"><span>18.5</span><span>19.0</span><span>19.5</span><span>20.0</span></div><div class="a num">● e₁</div><div class="b num">■ e₂</div></div>"""
group=None
lo=min(18.5,min(min(r['e1_mHa'],r['e2_mHa']) for r in rows))
assert lo==18.5
for r in rows:
    label=('Imported control' if r['imported'] else 'New table')+' · '+' / '.join(map(str,r['shape']))
    if label!=group:
        group=label
        s+=f'<div class="group">{label}</div>'
    a,b=r['e1_mHa'],r['e2_mHa']
    s+=f"""<div class="line"><div class="name">{html.escape(r['name'])}</div><div class="track"><i class="a" style="left:{(a-lo)*100/(20-lo):.4f}%"></i><i class="b" style="left:{(b-lo)*100/(20-lo):.4f}%"></i></div><div class="num">{a:.4f}</div><div class="num">{b:.4f}</div></div>"""
Path('passes.html').write_text(s+'</body></html>',encoding='utf8')

