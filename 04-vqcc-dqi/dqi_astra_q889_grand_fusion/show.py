# SPDX-License-Identifier: Apache-2.0
"""Compact self-contained comparison for the selected official run."""
from pathlib import Path
import json
def chart(data,rep):
    target=Path(__file__).with_name('resources.html')
    report=data['verified']
    actual=report['score']/1e9
    lo=data['low']/1e9
    hi=data['high']/1e9
    average=data['multi_salt']['mean_cost']/1e9
    marks=[(290,'Stretch'),(304.51,'Public'),(317.51,'Clean source')]
    def pos(x):return (x-287)/33*100
    refs=''.join(f'<div class="rule" style="left:{pos(x):.6f}%"><span>{name}<strong>{x:g}B</strong></span></div>' for x,name in marks)
    page="""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>DQI resource costs</title>
<style>
*{box-sizing:border-box}
body{margin:0;color:var(--foreground,#20222a);font:13px/1.45 var(--font-sans,system-ui,sans-serif);font-variant-numeric:tabular-nums}
.axis{position:relative;margin:0 12px;height:147px}
p{margin:0}.row,.foot{display:flex;justify-content:space-between;align-items:baseline;gap:12px}
.row{font-size:13px;font-weight:550}
.hint,.foot,.rule{color:var(--muted-foreground,#78808d);font-size:12px;font-weight:400}
.track{position:absolute;top:69px;height:3px;left:0;right:0;background:var(--border,#bfc6ce)}
.rule{position:absolute;top:57px;height:29px;border-left:1px dashed var(--muted-foreground,#8c94a0)}
.rule span{position:absolute;top:38px;white-space:nowrap;transform:translateX(-50%);text-align:center}
.rule:last-of-type span{transform:translateX(-68%)}.rule strong{display:block;color:var(--foreground,#20222a);font-weight:570}
.tick,.point{position:absolute;top:70px;transform:translate(-50%,-50%);border-radius:50%}
.point{background:var(--chart-1,#197965);width:12px;height:12px;box-shadow:0 0 0 2px var(--background,#fff)}
.point span{position:absolute;bottom:22px;right:-9px;font-size:13px;font-weight:600;white-space:nowrap;color:var(--foreground,#20222a)}
.range{position:absolute;height:9px;top:66px;background:var(--chart-1,#197965);opacity:.48;min-width:2px;border-radius:4px}
.foot{border-top:1px solid var(--border,#d4d7da);padding-top:10px;flex-wrap:wrap;gap:5px}
@media(max-width:440px){.rule span{font-size:11px}.row{font-size:12px}.hint{font-size:11px}.axis{margin:0 15px}}
</style>
<body><main><div class="row"><span>DQI cost in billions</span><span class="hint">Lower is better</span></div>
<div class="axis" role="img" aria-label="SCORE cost compared with the stretch, public and clean-source thresholds.">
<div class="track"></div><div class="range" style="left:FROM%;width:SPAN%"></div>
<div class="point" style="left:POINT%"><span>Verified · SCORE</span></div>MARKS</div>
<div class="foot"><span>Three-draw mean <b>AVERAGE</b></span><span>Observed range <b>LIMITS</b></span></div>
</main></body></html>"""
    for key,value in dict(SCORE=f'{actual:.3f}B',FROM=f'{pos(lo):.6f}',SPAN=f'{pos(hi)-pos(lo):.6f}',POINT=f'{pos(actual):.6f}',MARKS=refs,AVERAGE=f'{average:.3f}B',LIMITS=f'{lo:.6f}B – {hi:.6f}B').items():
        page=page.replace(key,value)
    target.write_text(page,encoding='utf-8')
if __name__=='__main__':
    root=Path(__file__).resolve().parent
    chart(json.loads((root/'results.json').read_text()),json.loads((root/'widths.json').read_text()))
