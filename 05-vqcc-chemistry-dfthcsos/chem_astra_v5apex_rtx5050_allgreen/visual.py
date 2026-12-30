# SPDX-License-Identifier: Apache-2.0
"""A local comparison of measured errors with the requested acceptance limit."""
import csv,html
from pathlib import Path
base=Path(__file__).resolve().parent
def read(name):return list(csv.DictReader((base/name).open(encoding='utf-8')))
def figure():
    c=read('continuous.csv');f=read('finalists.csv');r=read('releases.csv')
    chosen={x['shape']:x for x in f}
    lines=[]
    for a in c:
        name=a['shape']
        e=float(a['e_c_mHa']);out=chosen.get(name)
        t=float(out['e2_mHa']) if out else None
        end=100*(t if t else e)/27
        color='var(--success)' if t and t<=19.95 else 'var(--destructive)'
        tip=f'{name} · continuous {e:.6f} mHa'
        if t:tip+=f' · recovered {t:.6f} mHa'
        a2=(f'<span style="color:{color}">{t:.3f}</span>' if t else '<span>—</span>')
        dot=(f'<i style="left:{end:.4f}%;background:{color}"></i>' if t else '')
        lines.append(f'<div class="row" title="{html.escape(tip)}"><span>{name}</span><div class="track"><b style="width:{100*e/27:.4f}%"></b>{dot}</div><span>{e:.3f}</span>{a2}</div>')
    compact=[]
    for item in sorted(r,key=lambda x:float(x['projected_M'])):
        bits=[int(x) for x in item['m16'].split()]
        nm=item['archive'].removesuffix('.npz').replace('submission_11_127_37','').strip('_') or 'control'
        nm={'f2r7':'2 × 7','f2r6':'2 × 6','repairfollow2':'2 × 7 GPU','refit':'2 × 7 refit','f1r8':'1 × 8','control':'Control'}[nm]
        groups=''.join(f'<div class="unit {("strong" if j and v<=24 else "")}" title="Batch {j}, {v} active bits">{v}</div>' for j,v in enumerate(bits))
        compact.append(f'<div class="batch"><span>{nm}</span><div class="blocks">{groups}</div><span>{float(item["e2_mHa"]):.4f}</span></div>')
    text="""<!doctype html><html lang="en"><meta charset="utf-8">
<style>
body{font-family:var(--font-sans);font-size:13px;line-height:1.45;color:var(--foreground)}
h3{font-size:15px;font-weight:650;margin:3px 0 7px}.sub{color:var(--muted-foreground);font-size:12px;margin:2px 0 10px}
.row,.batch{font-family:var(--font-mono);font-size:12px;display:grid;align-items:center;gap:8px;margin:9px 0;grid-template-columns:87px 1fr 64px 70px}
.batch{grid-template-columns:102px 1fr 64px}.row span:nth-last-child(-n+2),.batch>span:last-child{text-align:right}
.track{height:8px;background:var(--secondary);border-radius:8px;position:relative}
.track:after{content:'';position:absolute;left:73.888889%;top:-10px;height:29px;border-left:1px dashed var(--warning)}
.track b{display:block;height:100%;border-radius:8px;background:var(--chart-1)}
.track i{position:absolute;height:10px;width:10px;top:-1px;margin-left:-5px;border-radius:100%}
.head{font-family:var(--font-sans);font-size:11px;color:var(--muted-foreground)}.blocks{display:grid;grid-template-columns:repeat(15,1fr);gap:2px}
.unit{background:var(--secondary);border-radius:3px;text-align:center;padding:3px 0;font-size:10px}
.strong{background:var(--success-surface);color:var(--success);box-shadow:inset 0 0 0 1px var(--success);font-weight:700}
hr{margin:18px 0;border:0;border-top:1px solid var(--border)}
@media(max-width:530px){.row,.batch{font-size:10px;gap:4px;grid-template-columns:66px 1fr 48px 51px}.batch{grid-template-columns:80px 1fr 48px}.unit{font-size:8px}.blocks{gap:1px}.head{font-size:10px}}
</style><body>
<h3>Two-body error by shape</h3><div class="sub">Bars show continuous error. Dots show CPU-verified integer tables. The dashed line marks 19.95 mHa. A dash in the last column means no lock was run.</div>
<div class="row head"><span>R / B / C</span><div>mHa</div><span>Cold fit</span><span>Recovered</span></div>
""" + ''.join(lines) + """
<hr><h3>Active bits on strict 11/127/37 releases</h3>
<div class="sub">Rows show followers × checks. Batches 0–14 show canonical widths. Highlighted batches also retain at most 24 bits after the sign rewrite.</div>
<div class="batch head"><span>Variant</span><div>Batch width</div><span>e₂, mHa</span></div>
""" + ''.join(compact) + '</body></html>'
    (base/'comparison.html').write_text(text,encoding='utf-8')
if __name__=='__main__':figure()
