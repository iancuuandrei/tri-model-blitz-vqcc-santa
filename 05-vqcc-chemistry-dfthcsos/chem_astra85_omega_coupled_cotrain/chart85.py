# SPDX-License-Identifier: Apache-2.0
"""Compact comparison generated only from reconstructed official receipts."""
import json
from pathlib import Path
data=json.loads(Path('audit.json').read_text(encoding='utf-8-sig'))
rows=[v['row'] for v in data['results'].values()]
out=['''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<style>
body{margin:0;font:13px var(--font-sans);color:var(--foreground);font-variant-numeric:tabular-nums}
main{width:100%}.r{display:grid;grid-template-columns:112px minmax(95px,1fr) 65px 62px;gap:8px;align-items:center;min-height:33px}
.h{font-size:11px;color:var(--muted-foreground);border-bottom:1px solid var(--border)}.val{text-align:right}
.group{margin:12px 0 3px;font-size:12px;font-weight:600}.track{position:relative;height:32px}
.track:before{content:"";position:absolute;inset:0 auto 0 25%;border-left:1px dashed var(--muted-foreground)}
.track:after{content:"";position:absolute;height:3px;top:15px;left:var(--left);width:var(--span);background:var(--border)}
.dot{position:absolute;width:9px;height:9px;top:12px;border-radius:50%;transform:translateX(-50%);z-index:1}
.old{background:var(--muted-foreground)}.new{background:var(--col)}.newnum{color:var(--col);font-weight:600}
.pass{--col:var(--success)}.miss{--col:var(--warning)}.axis{position:relative;height:14px;font-size:10px;color:var(--muted-foreground)}
.axis span{position:absolute;transform:translateX(-50%)}.note{color:var(--muted-foreground);font-size:11px;line-height:1.55;margin-top:8px}
@media(max-width:500px){.r{grid-template-columns:64px minmax(68px,1fr) 53px 53px;gap:5px;font-size:12px}.h{font-size:10px}}
</style><main><div class="r h"><div>e₂ · mHa</div><div class="axis"><span style="left:25%">20 gate</span><span style="left:75%">30</span></div><div class="val">Frozen</div><div class="val">Best</div></div>''']
for L,ms,n in [(12,[24,22,18,16],2),(6,[30,22],1)]:
    out.append(f'<div class="group">{n} {"locks" if n>1 else "lock"} · L = {L} · 42 copies</div>')
    for m in ms:
        candidates=[r for r in rows if (r['C'],r['locks'],r['m'],r['L'])==(42,n,m,L)]
        best=min((r for r in candidates if r['id']!=r['control']),key=lambda r:(not r['passed'],r['e2_mHa']))
        old=data['results'][best['control']]['row']
        a=old['e2_mHa'];b=best['e2_mHa']
        x,y=(a-15)*5,(b-15)*5
        css='pass' if best['passed'] else 'miss'
        out.append(f'<div class="r {css}" title="{old["id"]} → {best["id"]}"><div>m = {m}</div><div class="track" style="--left:{min(x,y)}%;--span:{abs(x-y)}%"><i class="dot old" style="left:{x}%"></i><i class="dot new" style="left:{y}%"></i></div><div class="val">{a:.3f}</div><div class="val newnum">{b:.3f}</div></div>')
out.append('''<div class="note">Green indicates all chemistry gates passed. Amber indicates a miss. Best selects passing rows first, then the lowest e₂. Extra recovery and terminal reordering are included. Two controls are local replays of the frozen method.</div></main></html>''')
Path('comparison85.html').write_text('\n'.join(out),encoding='utf8')
