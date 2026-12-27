# SPDX-License-Identifier: Apache-2.0
"""Recover the actual locator polynomial and identify singular chart cells from recorded states."""
from pathlib import Path
import sys,json
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'fusion/fixed_input/runs/20261118T033800Z-dqi-block-source'))
from quadratic import M,places,deflate,mul,scale,add

def gcd(a,b):
    while M.trim(b):
        _,r=M.pdivmod(a,b)
        a,b=b,r
    return scale(a,M.inv(a[-1]))

def deflation(d,order):
    a=[M.sqrt(v) for v in d[1::2]]
    b=[M.sqrt(v) for v in d[::2]]
    if not a[-1]:return dict(reason='leading_zero')
    b=add(b,scale(a,M.div(b[-1],a[-1])))
    for depth,j in enumerate(order):
        m=places[j]
        row,why=deflate(a,b,m)
        if why:
            return dict(reason=why,depth=depth,delta=m.d,place=j,first_residue=m.reduce(b),odd_input=a,reduced_even=b)
        r,q,a,b=row
    return dict(reason='zero_leaf' if not b or not b[0] else None,terminal=b[:1])
def read(fixture,state,r):
    n,d=[69,70],[66,67,68]
    for j in reversed(range(33)):n,d=d,n+[2*j,2*j+1]
    x=list(map(int,state))
    # Eight HMR wires at entry are freed then reallocated LIFO as the
    # low eight bits of the carry. The geometry stage writes logical 1 as 128.
    if r:x[70]=int(f'{x[70]&255:08b}'[::-1],2)|(x[70]&3840)
    d=[x[j] for j in d]
    physical=[1]
    for j in fixture['positions']:physical=mul(physical,[M.EXP[(j+r)%4095],1])
    padding,rem=M.pdivmod(d,physical)
    assert not M.trim(rem) and d[-1]
    pad=scale(padding,M.inv(padding[-1]))
    assert mul(physical,pad)==scale(d,M.inv(d[-1]))
    h=gcd(d,[z if j%2 else 0 for j,z in enumerate(d) if j])
    repeated=[]
    for j in range(17):
        q=[2048^(2*j)^M.mul(2*j,2*j),1,1]
        if mul(q,q)==h:repeated.append(j)
    order=list(range(8))
    current=deflation(d,order)
    swapped=None
    if current['reason'] in ('first_residue','second_residue'):
        i=current['depth']
        j=i+1 if i+1<len(order) else i-1
        order[i],order[j]=order[j],order[i]
        swapped=deflation(d,order)
    return dict(rotation=r,weight=fixture['weight'],physical_roots_in_D=fixture['weight'],D=d,padding=pad,
        gcd_derivative=h,repeated_quadratic=repeated,deflation=current,
        diagnostic_adjacent_order=order,diagnostic_adjacent_result=swapped)
def main():
    ctrl=json.loads((root/'receipts/locator_control.json').read_text())
    top=json.loads((root/'receipts/fixtures.json').read_text())[0]
    assert ctrl['geometry'][70]==1
    reports=dict(original=read(top,ctrl['synthesis'],0))
    for label in ('holdout','paired'):
        c=json.loads((root/f'receipts/{label}_trace.json').read_text())
        assert c['stage_snapshots']['geometry'][70]==128
        reports[label]=read(c['fixture'],c['stage_snapshots']['synthesis'],c['rotation'])
    assert reports['original']['repeated_quadratic']==[12] and reports['paired']['repeated_quadratic']==[11]
    assert reports['holdout']['gcd_derivative']==[1] and reports['holdout']['deflation']['reason']=='first_residue'
    for label,data in reports.items():
        print(label,data['weight'],data['repeated_quadratic'],data['deflation']['reason'],data['deflation']['depth'],data['diagnostic_adjacent_result']['reason'])
    (root/'receipts/locator_causes.json').write_text(json.dumps(reports,indent=2))
if __name__=='__main__':main()
