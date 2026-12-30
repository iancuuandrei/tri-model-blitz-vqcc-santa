# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import json
z=json.loads(Path('results.json').read_text())
rows=sorted(z['primary'],key=lambda x:(not x['below238_at3217'],x['e_c_mHa']))
html="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<style>
body{margin:0;color:var(--foreground,#202830);font:13px var(--font-sans,system-ui);font-variant-numeric:tabular-nums}
.head,.row{display:grid;grid-template-columns:81px 1fr 67px 77px;gap:8px;align-items:center}
.head{font-size:11px;color:var(--muted-foreground,#78808a);padding-bottom:7px;border-bottom:1px solid var(--border,#ddd)}
.row{min-height:32px}
.row>*:nth-child(n+3),.head>*:nth-child(n+3){text-align:right}
.track{height:8px;position:relative;background:var(--secondary,#edf1f3);border-radius:8px}
.track:after{content:'';position:absolute;left:25%;top:-5px;height:18px;border-left:1.5px dashed var(--foreground,#2a3642)}
.line{height:8px;border-radius:8px;background:var(--chart-2,#517caa)}
.pass .line{background:var(--success,#198560)}
.pass b{color:var(--success,#198560)}
.other .line{background:var(--muted-foreground,#8a949e)}
p{font-size:12px;line-height:1.55;color:var(--muted-foreground,#75828d);margin:7px 0}
.g{font-size:11px;font-weight:600;letter-spacing:.04em;text-transform:uppercase;margin:15px 0 6px}
@media(max-width:450px){body{font-size:12px}.row,.head{grid-template-columns:68px 1fr 52px 63px;gap:5px}}
</style>
<body><div class="head"><div>R / B / C</div><div>13.5 gate</div><div>mHa</div><div>Projected</div></div>"""
for group in [True,False]:
    html+='<div class="g">'+('Under 238M at 3,217 CCX per pass' if group else 'Controls above 238M at the same loader cost')+'</div>'
    for x in rows:
        if x['below238_at3217']!=group:continue
        flag='other' if not group else 'pass' if x['eligible'] else ''
        e=x['e_c_mHa']
        caption='/'.join(map(str,x['shape']))
        html+=f"""<div class="row {flag}" title="λ_eff {x['official']['lambda_eff']:.9f}"><div>{caption}</div><div class="track"><div class="line" style="width:{(e-11)*10:.4f}%"></div></div><b>{e:.4f}</b><div>{x['resources']['scenarios']['3217']/1e6:.2f}M</div></div>"""
html+='<p>Bars span 11–21 mHa. The dashed line marks 13.5 mHa. Each row uses the lowest replayed error with λ_eff below 47. Projections assume continuous λ_eff and a hypothetical loader.</p></body></html>'
Path('comparison.html').write_text(html,encoding='utf-8')

