# SPDX-License-Identifier: Apache-2.0
"""Attribute width trades on common controls. Prices use the full zero-error multiplier."""
from pathlib import Path
import csv, json, math
from fractions import Fraction
w=Path(__file__).resolve().parents[1]
e=w/'evidence'
def load(name):return json.loads((e/(name+'.json')).read_bytes())
def rows(name):
    with (e/(name+'.csv')).open('r',encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(name,data):
    with (e/(name+'.csv')).open('x',encoding='utf-8',newline='') as f:
        out=csv.DictWriter(f,fieldnames=data[0].keys());out.writeheader();out.writerows(data)
def main():
    ctrl=load('paired')
    ref=load('parent')
    old={r['stage']:float(r['old_mean']) for r in rows('stages')}
    same=sum(old.values())
    assert same-ctrl['mean_toffoli']==1267.19580078125
    R=Fraction('1.1912604648115832')
    prices={'baseline':Fraction(str(ref['mean_cost'])),'304_332B':304332000000,
            '300B':300000000000,'298B':298000000000,'288B':288000000000}
    def qprice(q):return R*q*q
    names=('extract','terminal','synthesis','converter')
    def excess(stages):return sum(stages[n+'_return']-stages[n] for n in names)
    changes=[];gaps=[]
    for row in rows('paired_widths'):
        q=int(row['Q']); policy=row['policy'];sample='paired' if policy=='integrated' else Path(row['file']).stem
        rec=load(sample)
        assert rec['circuit_sha256']==row['sha256']
        assert rec['inputs_sha256']==ctrl['inputs_sha256'] and rec['num_qubits']==q
        assert rec['shots']==2048 and rec['value_errors']==rec['phase_errors']==0
        means={k:v/2048 for k,v in rec['charged_shot_gates'].items()}
        assert list(means)==list(old) and sum(means.values())==float(row['T_mean'])
        for st in old:
            control=ctrl['charged_shot_gates'][st]/2048
            changes.append(dict(Q=q,policy=policy,stage=st,shots=2048,baseline=old[st],
                                integrated=control,measured=means[st],change_from_baseline=means[st]-old[st],
                                change_from_integrated=means[st]-control))
        t=Fraction(sum(rec['charged_shot_gates'].values()),2048)
        assert abs(float(t*qprice(q))-float(row['score_projection']))<0.001
        delta=excess(means)
        data=dict(Q=q,policy=policy,T_mean=float(t),saved_from_paired_baseline=same-float(t),
                  saved_from_paired_integrated=ctrl['mean_toffoli']-float(t),return_excess=delta,
                  score_if_return_matched_forward=float((t-Fraction(delta))*qprice(q)))
        for label,target in prices.items():
            gap=t-target/qprice(q)
            data['gap_T_to_'+label]=float(gap)
            const=max(0,math.floor(gap)+1)
            assert (t-const)*qprice(q)<target and (not const or (t-const+1)*qprice(q)>=target)
            data['constant_saving_to_beat_'+label]=const
        gaps.append(data)
        print('%s %s  extra at return %.6f  tie baseline %+9.3f  beat supplied leader %s  below 300B %s' %
            (q,policy,delta,data['gap_T_to_baseline'],data['constant_saving_to_beat_304_332B'],data['constant_saving_to_beat_300B']))
    assert len(gaps)==13 and len(changes)==169
    write('wide_stage_deltas',changes)
    write('remaining',gaps)
if __name__=='__main__':main()

