# SPDX-License-Identifier: Apache-2.0
"""At fixed zero errors, compare width budgets conditional on the same gate activity.

Retention uses the same native site table for every width. For q>=895 the
combined estimate reserves six fresh wires exclusively for inverse substitution.
The residual allowance goes to retention. The optimistic column separately
allocates the entire budget to both passes, ignoring possible interference.
"""
from pathlib import Path
import math, json, csv
ROOT=Path(__file__).resolve().parent
def read(p):return json.loads((ROOT/p).read_text())

def run():
    pp='fusion/post_0_8/'
    with (ROOT/pp/'sweep.csv').open() as f:
        keep={int(r['Q']):int(r['saved'])for r in csv.DictReader(f) if r['saved']}
    native=read('fusion/full.resources.json')
    alt=read('fusion/width_merged/q895.resources.json')
    base=read('fusion/width_merged/q889.resources.json')
    r=read('scoring.json')['repetition_k0_to_k6'][0]
    ctrl=ROOT/'receipts/fusion59/engine-0.json'
    anchor=read(ctrl)['toffoli_count'] if ctrl.exists() else base['static_T']
    use='Rust full-size default mean' if ctrl.exists() else 'static T'
    delta=base['static_T']-alt['static_T']
    stats=read(pp+'post.json')
    assert native['static_T']-keep[889]-stats['removed']-4==base['static_T']
    assert delta>0
    rows=[]
    for q in range(889,901):
        tx=keep[q]-keep[889]
        inv=delta if q>=895 else 0
        combined=(keep[q-6]-keep[889]+inv) if inv else tx
        save=max(tx,combined)
        t=anchor-save
        eq=anchor*(1-(889/q)**2)
        rec=dict(Q=q,retained=keep[q],extra_retained=tx,extra_from_inverses=inv,
            combined_estimate_saved=combined,optimistic_two_pass_saving=tx+inv,
            break_even_total=eq,break_even_per_added_q=eq/(q-889) if q>889 else 0,
            T_estimate=t,price_estimate=r*q*q*t,optimistic_price=r*q*q*(anchor-inv-tx))
        rows.append(rec)
    assert min(rows,key=lambda a:a['optimistic_price'])['Q']==889
    resource=dict(method='Conditional on the same shot activity and zero failures. Combined values are plans. They are not scores from official verification.',
        anchor=use,base_T=anchor,native_Q=native['Q'],static_889=base['static_T'],static_895=alt['static_T'],R=r,
        planned_min=889,score_target_304510=304.51e9/(889**2*r),score_target_290=290e9/(889**2*r),
        rows=rows)
    (ROOT/'widths.json').write_text(json.dumps(resource,indent=2))
    with (ROOT/'widths.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    print(rows[6],rows[-1])
if __name__=='__main__':run()
