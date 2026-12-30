# SPDX-License-Identifier: Apache-2.0
"""Retain the four weave flags only for the lifetime of the four-clock transform.
Measure three labels after the group. Recreate them from the quotient frontier.
The inner shears and four-clock identity are imported from max_weave.
"""
from fold import ROOT11,ROOT10,finish11
from dual_solver17 import *
from all_patterns import histories
import importlib.util
def member():
    path=ROOT11/'max_weave'/'check.py'
    tag=read(ROOT11/'COUNCIL.json')['max_weave']
    assert digest(path)==tag['script_sha256']
    info=read(path.with_name('receipt.json'))['VERIFIED']
    assert digest(path.with_name('receipt.json'))==tag['receipt_sha256']
    for k,h in info['sources_sha256'].items():assert digest(path.parent/k)==h,k
    spec=importlib.util.spec_from_file_location('dqi_weave',path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod
mw=member()
from carry35 import pay

def solve_gates(s,w,reverse):
    old=s.hmr_targets.copy(),s.hmr_paid.copy()
    price=Counter();begin=s.t_count()
    rows=[w[36:70:2],w[37:70:2]]
    steps=mw.base.arrange(w);shift=mw.shift
    def charge(name,fn,*args):
        return mw.bill(s,price,name,fn,*args)
    def mark(i,j,z,up):
        a,c,_=steps[i]
        if i==3:charge('front4',mw.last_front,steps[2],j,up,z)
        else:charge('controls',shift.front,a,c,j,up,z)
    def visit(i,j,t,up):
        if i==3:mw.fourth(s,steps[:4],rows,held[:3]+[j],up,reverse,price,True)
        else:mw.stage(s,steps[i],rows,13 if i<3 else None,j,t,i==2,up,reverse,price,True)
    def swap_prefix(up):
        for i in (range(2,-1,-1) if up else range(3)):
            charge('prefix',cswap,held[i],steps[i][0][0],steps[i+1][0][0])
    shift.HOLD=4
    charge('prepare',mw.base.four.initial,w[:36:2],w[1:36:2],False)
    held=[];debts={};t=None
    for i,(a,c,pr) in enumerate(steps):
        j=s.alloc(1);z=s.alloc(1)
        mark(i,j,z,False)
        debts[i]=dict(stop=s.hmr(z))
        visit(i,j,t,False)
        if i<3:held.append(j)
        if i==3:
            swap_prefix(False)
            for k,flag in enumerate(held):debts[k]['head']=s.hmr(flag)
            held=[]
        if i>=4:debts[i]['tag']=s.hmr(t)
        t=j
    charge('controls',zero,steps[-1][0][0],t);s.release(t)
    shift.HOLD=0
    shift.diagonal(s,steps,rows,reverse,price,False,[])
    shift.HOLD=4
    j=s.alloc(1);charge('controls',zero,steps[-1][0][0],j)
    z=s.alloc(1);s.cx(j,z)
    for i in range(16,-1,-1):
        a,c,pr=steps[i];note=debts.pop(i)
        if i==3:
            for k in range(3):
                bit=s.alloc(1)
                charge('prefix',zero,steps[k][0][0],bit)
                pay(s,debts[k].pop('head'),[bit])
                held.append(bit)
            swap_prefix(True)
        if i>=4:
            t=s.alloc(1);charge('controls',zero,pr[0],t)
            pay(s,note.pop('tag'),[t])
        else:t=held[i-1] if i>0 else None
        pay(s,note.pop('stop'),[z]);assert not note
        visit(i,j,t,True)
        prev=None
        if i:
            prev=s.alloc(1);s.ccx(t,j,prev);price['controls']+=1
        mark(i,j,z,True)
        j,z=t,prev
    charge('prepare',mw.base.four.initial,w[:36:2],w[1:36:2],True)
    assert not debts and s.live==852 and (s.hmr_targets,s.hmr_paid)==old
    assert sum(price.values())==s.t_count()-begin
    return dict(price)

def main():
    check7();quick='--fast' in sys.argv
    x,y,c=inputs(quick)
    a=gate_test(x,y,solve_gates)
    if quick:return
    px,py,h=histories();b=gate_test(px,py,solve_gates)
    base=read(ROOT11/'max_weave'/'receipt.json')['VERIFIED']
    for k in ('rows','input_sha','output_sha'):
        assert a[k]==base['physical'][k] and b[k]==base['synthetic'][k]
    for k in ('peak_Q','forward_T','return_T','forward_ops','return_ops'):assert a[k]==b[k]
    assert a['peak_Q']<889
    finish11('local_weave',dict(cohorts=c,histories=h,physical=a,synthetic=b,
            scope='Four-step solver on the common admitted inputs and all 6764 step patterns.'),
            dict(build=False,new_score=None,net_saving=None,missing=['long gaps','input preparation','assembly and global tests']))
if __name__=='__main__':main()
