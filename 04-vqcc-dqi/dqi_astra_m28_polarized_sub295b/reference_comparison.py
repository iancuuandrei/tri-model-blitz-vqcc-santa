# SPDX-License-Identifier: Apache-2.0
"""Reconcile the published aggregate gate counts and the two earlier local baselines."""
from pathlib import Path
import hashlib,json,csv,statistics,re,io
here=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_text())
def checked(row):
    p=here.parents[2]/row['path']
    b=p.read_bytes()
    assert hashlib.sha256(b).hexdigest()==row['sha256'],row['path']
    return b.decode('utf-8-sig')
def records():
    manifest=read(here/'SOURCES.json')
    def item(label):
        row,=[i for i in manifest if i['role']==label]
        return checked(row)
    width=list(csv.DictReader(io.StringIO(item('arithmetic correction'))))
    v2=json.loads(item('V2 mean'))
    control=json.loads(item('330565 static control'))
    source=item('M15/M28 evidence')
    cost_line,=[line for line in source.splitlines() if 'S1_v74 =' in line]
    def obtain(k):
        val,=re.findall(r'\b'+k+r' = ([\d,]+)',cost_line)
        return int(val.replace(',',''))
    m28=dict(S1=obtain('S1_v74'),S2=obtain('S2_p14v21'),S3=obtain('S3_v50_p50'))
    assert m28==dict(S1=122342,S2=67361,S3=82789)
    assert '44,162.39 T_dyn' in cost_line and '+10,976 T' in cost_line
    m28['S4']=44162.39
    stages={k:[i['stage'] for i in width if i['stage'].removesuffix('_return') in tags] for k,tags in dict(S1={'extract','terminal'},S2={'synthesis'},S3={'converter'},S4={'chien'}).items()}
    summaries={}
    for q in (889,900):
        data={x['stage']:float(x[f'combined_Q{q}_charged']) for x in width}
        totals={k:sum(data[n] for n in v) for k,v in stages.items()}
        assert abs(sum(totals.values())-sum(data.values()))<1e-8
        summaries[q]=dict(groups=totals,mean_T=sum(data.values()),Q2T=q*q*sum(data.values()),
            same_repetition_factor=True,nominal_S1_S3_gap=sum(totals[k]-m28[k] for k in ('S1','S3')))
    assert summaries[900]['Q2T']>summaries[889]['Q2T']
    control_costs={row['stage']:row['static_T'] for row in control['stages']}
    with (here/'stages.csv').open() as f:
        csv_rows=list(csv.DictReader(f))
    assert {row['stage']:int(row['control_V2_static']) for row in csv_rows}==control_costs
    new_costs={row['stage']:int(row['final_static']) for row in csv_rows}
    assert control['sha256']==v2['sha256'] and v2['shots']==307200 and control['Q']==889
    base=sum(control_costs.values())
    assert base==330565 and sum(new_costs.values())==329929
    runs=[read(here/f'focus/receipts/full/engine-{i}.json') for i in range(3)]
    assert [r['salt'] for r in runs]==v2['salts'] and all(r['circuit_sha256']!=v2['sha256'] for r in runs)
    scores=[r['score'] for r in runs]
    charges=[r['toffoli_count'] for r in runs]
    new_mean=statistics.mean(charges)
    control_detail=dict(sha256=v2['sha256'],shots=v2['shots'],errors=v2['errors'],mean_T=v2['mean_T'],
                        mean_cost=v2['mean_cost'],static_T=base,salts=v2['salts'],source='prior engine sweep, different circuit digest and sampled inputs')
    current=dict(sha256=runs[0]['circuit_sha256'],mean_T=new_mean,mean_cost=statistics.mean(scores),
                 static_T=sum(new_costs.values()),static_saving=base-sum(new_costs.values()),
                 effective_saving=v2['mean_T']-new_mean,score_increase=statistics.mean(scores)-v2['mean_cost'],
                 required_T_at_900_for_same_factor=new_mean*(889/900)**2)
    return dict(width_experiment=summaries,ledger=m28,V2=control_detail,candidate=current)
if __name__=='__main__':
    data=records()
    with (here/'receipts/reference-comparison.json').open('x') as out:json.dump(data,out,indent=2)
    print(json.dumps(data,indent=2))
