# SPDX-License-Identifier: Apache-2.0
"""A double gap through two scalar eliminations with a single off-diagonal J.
The lead of the first quotient moves one frame so the two traversals
recognize the block from their own physical input. No outside degree.
"""
from dual_solver17 import *
import importlib.util
def member():
    p=ROOT10/'max_fuse'/'check.py'
    tag=read(ROOT10/'COUNCIL.json')['max_fuse']
    assert digest(p)==tag['script_sha256']
    spec=importlib.util.spec_from_file_location('block4_dqi',p)
    q=importlib.util.module_from_spec(spec);spec.loader.exec_module(q)
    return q
four=member()

def arrange(w):
    a=w[1:36:2][::-1]
    c=w[:34:2][::-1]
    steps=[];prior=None
    for k in range(17,0,-1):
        steps.append((a,c,prior));prior=a[:2];a,c=c,a[2:]
    return steps

def rotate_one(s,j,c,back):
    for i in (range(len(c)-2,-1,-1) if back else range(len(c)-1)):
        cswap(s,j,c[i],c[i+1])

def pre(s,a,c,j,t,back):
    def cases():
        zero(s,a[0],t)
        if len(c)>1:zero(s,c[0],j);zero(s,c[0]+c[1],j)
    if not back:
        cases();rotate_one(s,j,c,False)
    stop=s.alloc(1)
    def marked():
        zero(s,a[0],stop);s.cx(t,stop)
    if not back:zero(s,c[0],stop)
    else:marked()
    cswap(s,stop,a[0],c[0])
    if not back:marked()
    else:zero(s,c[0],stop)
    s.release(stop)
    if back:
        rotate_one(s,j,c,True);cases()

def post(s,a,c,prior,j,t,back):
    def lanes():
        for u,v in zip(c[:-1],a[2:],strict=True):cswap(s,j,u,v)
    def switch():
        if prior is not None:cswap(s,t,a[0],prior[0])
    def cases():
        if len(c)>1:zero(s,c[0],j)
        if prior is not None:
            zero(s,prior[0],t);zero(s,prior[0]+a[0],t)
    if not back:
        lanes();rotate_one(s,j,c,True)
        switch();cases()
    else:
        cases();switch()
        rotate_one(s,j,c,False);lanes()

def clock(s,a,c,prior,rows,up,rev,price):
    k=len(c)
    j=s.alloc(1);t=s.alloc(1)
    def pay(name,fun,*args):
        p=s.t_count();fun(s,*args);price[name]+=s.t_count()-p
    def tail():
        four.add_product(s,a[:2][::-1],c[1:][::-1],a[2:][::-1])
    if not up:pay('in_control',pre,a,c,j,t,False)
    else:
        pay('out_control',post,a,c,prior,j,t,True)
        pay('den_tail',lambda s:tail())
    u=make(s,c[0],False)
    def top():
        if not up:scale(s,c[0],u,a[0],True)
        if up:scale(s,c[0],u,a[1],False)
        if k>=2:xorprod(s,a[0],c[1],a[1])
        if not up:scale(s,c[0],u,a[1],True)
        if up:scale(s,c[0],u,a[0],False)
    def payload():
        transpose=up!=rev
        for row in rows:
            h=row[k-1]
            if not up:scale(s,c[0],u,h,not rev)
            for x,y in zip(c[1:][::-1],row[:k-1],strict=True):
                if transpose:xorprod(s,x,y,h)
                else:xorprod(s,x,h,y)
            if up:scale(s,c[0],u,h,not rev)
    pay('den_head',lambda s:top());pay('payload',lambda s:payload())
    clear(s,c[0],u,False);price['reciprocal']+=102
    if not up:
        pay('den_tail',lambda s:tail());pay('out_control',post,a,c,prior,j,t,False)
    else:pay('in_control',pre,a,c,j,t,True)
    s.release(t);s.release(j)
    assert s.live==852

def diag(s,a,c,prior,rows,rev,price):
    n=len(c);t=s.t_count()
    j=s.alloc(1);Z=s.alloc(1)
    def flags():
        zero(s,a[0],Z)
        if prior is not None:zero(s,prior[0],j);zero(s,prior[0]+a[0],j)
    flags()
    diagonal(s,n,a[0],prior[1] if prior is not None else a[1],rows,j,Z,rev)
    flags();s.release(Z);s.release(j)
    price['diagonal']+=s.t_count()-t

def solve_gates(s,w,reverse):
    old=(s.hmr_targets.copy(),s.hmr_paid.copy())
    price=Counter();t=s.t_count()
    rows=[w[36:70:2],w[37:70:2]]
    steps=arrange(w)
    four.initial(s,w[:36:2],w[1:36:2],False)
    a=s.t_count()
    for u,c,pr in steps:clock(s,u,c,pr,rows,False,reverse,price)
    for u,c,pr in steps:diag(s,u,c,pr,rows,reverse,price)
    for u,c,pr in reversed(steps):clock(s,u,c,pr,rows,True,reverse,price)
    b=s.t_count()
    four.initial(s,w[:36:2],w[1:36:2],True)
    price['prepare_both']=a-t+s.t_count()-b
    assert sum(price.values())==s.t_count()-t
    assert old==(s.hmr_targets,s.hmr_paid)
    return dict(price)
def main():
    check7();quick='--fast' in sys.argv
    x,y,c=inputs(quick)
    ans=gate_test(x,y,solve_gates)
    if quick:return
    base=read(ROOT10/'receipts'/'common.json')['VERIFIED']
    assert base['cohorts']==json.loads(json.dumps(c))
    for k in ('rows','input_sha','output_sha'):assert ans[k]==base['physical'][k]
    diff=sum(base['physical'][k]-ans[k] for k in ('forward_T','return_T'))
    print('VERIFIED same ports',diff,flush=True)
    finish10('split17',dict(cohorts=c,physical=ans,local_drop_T=diff,
           scope='17 scalar stages with double gaps, stops and an off-diagonal treatment.'),
           dict(build=False,net_saving=None,new_score=None,missing=['long gaps','tape production','global qualification']))
if __name__=='__main__':main()
