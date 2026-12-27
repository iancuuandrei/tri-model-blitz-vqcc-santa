# SPDX-License-Identifier: Apache-2.0
"""Conditional forecasts only. No hidden success assumption or interpolated widths."""
import csv, json, os, sys, statistics
from pathlib import Path
root=Path(__file__).resolve().parent
os.environ.setdefault('QHDL_WORK',str(root/'qhdl/work'))
os.environ.setdefault('QHDL_OUTPUTS',str(root/'receipts'))
os.environ.setdefault('QHDL_OFFICIAL_ROOT',str(root.parents[1]/'data/official'))
os.environ.setdefault('QHDL_DATASET',str(root/'qhdl/no_public_circuits'))
sys.path.insert(0,str(root.parents[2]/'00-alphaevolve-arena/research/sota_repos/manwithacat-tools/scripts'))
import dqi_fast_rank as rank
for member in ['hybrid','early']:
    d=root/'receipts'/member
    sweep=root/member/'post_0_8/sweep.csv'
    if not sweep.exists():continue
    draws=[json.loads((d/f'engine-{i}.json').read_text()) for i in range(3)]
    known=statistics.mean(r['score'] for r in draws)
    profile=[dict(toffoli_mean=r['toffoli_count'],phase_errors=r['phase_errors'],value_errors=r['value_errors']) for r in draws]
    rows=list(csv.DictReader(sweep.open()))
    base=next(r for r in rows if r['Q']=='889')
    valid=[]
    for row in rows:
        row['predicted_mean_score_B']=''
        row['predicted_T']=''
        if not row['T']:continue
        change=int(row['T'])-int(base['T'])
        prediction=rank.predict(profile,change,int(row['Q']))
        row['predicted_mean_score_B']=prediction['expected_cost']/1e9
        row['predicted_T']=statistics.mean(t['toffoli_mean'] for t in profile)+change
        if row['Q']=='889':assert abs(known-prediction['expected_cost'])<0.01
        valid.append(row)
    best=min(valid,key=lambda r:r['predicted_mean_score_B'])
    # A conditional proof, independent of any calibration or confidence
    # interval. U is the exact number of unconditional charges in the raw
    # member, C is any nonnegative common conditional mean. Each planner
    # removal corresponds to one top-level CCX. The four AND merges are kept
    # fixed here to compare the same forecast model at every width.
    raw=json.loads((root/member/'full.resources.json').read_text())
    u=sum(r['unconditional_T'] for r in raw['stages'])
    final=json.loads((sweep.parent/'merged.resources.json').read_text())
    merges=int(base['T'])-final['static_T']
    assert merges==4 and u-int(base['saved'])-merges==sum(r['unconditional_T'] for r in final['stages'])
    assert [int(r['Q']) for r in valid]==list(range(889,941))
    slopes=[]
    for left,right in zip(valid,valid[1:]):
        q=int(left['Q'])
        g=int(right['saved'])-int(left['saved'])
        a=u-int(left['saved'])-merges
        delta=(2*q+1)*a-(q+1)**2*g
        assert delta>0
        slopes.append(dict(q=q,additional_saved=g,delta_Q2T_if_C_zero=delta,C_coefficient=2*q+1))
    proof=dict(model='Q^2 (U - retained(Q) - 4 + C) at fixed failure count and common conditional mean C >= 0',
               U=u,constant_merge_count=merges,minimum_at=889,steps=slopes,
               min_delta_Q2T_if_C_zero=min(r['delta_Q2T_if_C_zero'] for r in slopes),
               max_marginal_saving=max(r['additional_saved'] for r in slopes))
    (d/'width-proof.json').write_text(json.dumps(proof,indent=2)+'\n')
    with (d/'predicted.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    summary=dict(tier='dqi_fast_rank model',member=member,measured_Q=889,observed_mean=known,best=best,
        width_proof={key:value for key,value in proof.items() if key!='steps'},
        conditions='Each extra retained product removes one unconditional Toffoli. Hold the remaining merge count, failure counts and conditional mean charges fixed. Other widths were not simulated.')
    (d/'prediction.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(member,best)
