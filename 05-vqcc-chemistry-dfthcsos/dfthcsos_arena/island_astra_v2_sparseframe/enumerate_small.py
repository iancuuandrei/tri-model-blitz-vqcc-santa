"""Enumerate every low-RBC shape that can reach the pair-rank and B bounds."""
import csv,json,math
from pathlib import Path
import numpy as np
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1
from bounds import crossed,ky_fan_witness,reference

def evaluate(r,b,c,bits):
    m=SpinFreeData_V1(r,b,c,76,10,bits)
    o=m.outer_state_prep_qubit_cost();i=m.inner_state_prep_qubit_cost()
    outer=m.outer_state_prep();inner=m.inner_state_prep();rot=m.givens_rotations()
    q=o["persistent"]+i["persistent"]+max(o["temporary"],i["temporary"])+bits
    return dict(prep_outer=outer,prep_inner=inner,rotations=rot,min_Q=q,min_T=outer+inner+rot)

def enumerate_shapes(max_rbc=8192,min_rank=290):
    # R*min(B,C)>=290 implies max(B,C)<=floor(RBC/290).
    for b in range(10,max_rbc//min_rank+1):
        for c in range(1,max_rbc//min_rank+1):
            for r in range(math.ceil(min_rank/min(b,c)),max_rbc//(b*c)+1):
                yield r,b,c

def run():
    data=json.loads(Path('bounds.json').read_text())
    witness=ky_fan_witness(reference()[0])
    eff=data['lambda_eff_floor']
    e=np.load('realigned.npz'); sp=e['plus']; sm=e['minus']
    results={}
    rows=[]
    for r,b,c in enumerate_shapes():
        bc=crossed(r,b,sp,sm)
        bk=witness(r,b)
        base=dict(R=r,B=b,C=c,RBC=r*b*c,cross_bound=bc,ky_fan_bound=bk,rank_cap=r*min(b,c))
        if bc>.020:
            rows.append(dict(**base,status="cross"))
            continue
        if bk>.020:
            rows.append(dict(**base,status="ky_fan"))
            continue
        tests=[]
        for bits in range(7,11):
            a=evaluate(r,b,c,bits)
            tests.append(dict(bits=bits,**a,zero_angle_floor=eff*a['min_Q']*a['min_T']))
        best=min(tests,key=lambda x:x['zero_angle_floor'])
        status='score' if best['zero_angle_floor']>=130000000 else 'open'
        rows.append(dict(**base,status=status,**best))
    for cap in (4096,8192):
        subset=[r for r in rows if r['RBC']<=cap]
        passing=[r for r in subset if r['status']=='open']
        results[cap]=dict(after_pair_rank_and_B=len(subset),cross_exclusions=sum(r['status']=='cross' for r in subset),
                        additional_ky_fan_exclusions=sum(r['status']=='ky_fan' for r in subset),
                        score_exclusions=sum(r['status']=='score' for r in subset),open=len(passing),
                        relaxed_min=min(passing,key=lambda r:r['zero_angle_floor']),
                        open_B_range=[min(r['B'] for r in passing),max(r['B'] for r in passing)],
                        open_C_range=[min(r['C'] for r in passing),max(r['C'] for r in passing)])
    with open('low_rbc.csv','w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(max(rows,key=len)))
        writer.writeheader();writer.writerows(rows)
    Path('low_rbc.json').write_text(json.dumps(results,indent=2)+'\n')
    print(results,flush=True)

if __name__=='__main__':run()
