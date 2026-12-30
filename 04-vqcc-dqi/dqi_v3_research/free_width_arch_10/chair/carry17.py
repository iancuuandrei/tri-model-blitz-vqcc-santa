# SPDX-License-Identifier: Apache-2.0
"""A complete double pivot using exactly one scalar division per row and clock."""
from split17 import *
from carry35 import pay as settle_mask

def enter(s,a,c,j,t,up,debts):
    k=len(c)
    stop=s.alloc(1)
    def mark():
        if k<17:zero(s,a[0],t)
        if k>1:
            zero(s,c[0],j)
            zero(s,c[1],stop,j)
            s.cx(stop,j)
        else:zero(s,c[0],stop)
    if not up:
        mark();rotate_one(s,j,c,False)
        cswap(s,stop,a[0],c[0])
        debts[k]=dict(stop=s.hmr(stop))
    else:
        zero(s,a[0],stop);s.cx(t,stop)
        settle_mask(s,debts[k].pop('stop'),[stop])
        assert not debts.pop(k)
        cswap(s,stop,a[0],c[0])
        rotate_one(s,j,c,True)
        if k>1:
            s.cx(stop,j)
            zero(s,c[1],stop,j)
            zero(s,c[0],j)
        else:zero(s,c[0],stop)
        if k<17:zero(s,a[0],t)
        s.release(stop)

def leave(s,a,c,prior,j,t,up,debts):
    k=len(c)
    if up:
        if k>1:zero(s,c[0],j)
        if prior is not None:
            zero(s,prior[0],t)
            zero(s,prior[0]+a[0],t)
        settle_mask(s,debts[k].pop('j'),[j])
        settle_mask(s,debts[k].pop('t'),[t])
        if prior is not None:cswap(s,t,a[0],prior[0])
        rotate_one(s,j,c,False)
    for u,v in zip(c[:-1],a[2:],strict=True):cswap(s,j,u,v)
    if not up:
        rotate_one(s,j,c,True)
        if prior is not None:cswap(s,t,a[0],prior[0])
        debts[k].update(j=s.hmr(j),t=s.hmr(t))

def clock(s,a,c,prior,rows,up,rev,price,debts):
    k=len(c)
    j=s.alloc(1);t=s.alloc(1)
    def pay(name,fun,*args):
        p=s.t_count();fun(s,*args);price[name]+=s.t_count()-p
    def tail():
        four.add_product(s,a[:2][::-1],c[1:][::-1],a[2:][::-1])
    if not up:pay('in_control',enter,a,c,j,t,False,debts)
    else:
        pay('out_control',leave,a,c,prior,j,t,True,debts)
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
        pay('den_tail',lambda s:tail());pay('out_control',leave,a,c,prior,j,t,False,debts)
    else:
        pay('in_control',enter,a,c,j,t,True,debts)
        s.release(t);s.release(j)
    assert s.live==852


def full_diag(s,steps,rows,rev,price):
    start=s.t_count()
    # Ring of two flags. On the first half of a double, use the next
    # scale instead of zero. On every subsequent stop the payload is zero.
    def bit(i):
        if not 0<=i<16:return None
        r=s.alloc(1);zero(s,steps[i][0][0],r);return r
    def drop(i,r):
        if r is not None:
            zero(s,steps[i][0][0],r);s.release(r)
    keep=None
    for i in (range(16,-1,-1) if rev else range(17)):
        a,c,prior=steps[i];q=a[0];k=len(c)
        j=bit(i-1) if rev else keep
        z=keep if rev else bit(i)
        def aux():
            if z is not None:cadd(s,z,steps[i+1][0][0],q)
        def swap():
            if j is not None:
                for r in rows:cswap(s,j,r[k-1],r[k])
        def middle():
            if j is not None:
                b,done=mask(s,j,prior[1])
                for r in rows:xorprod(s,b,r[k],r[k-1])
                done()
        if rev:swap()
        else:middle()
        aux();u=make(s,q,False)
        for r in rows:scale(s,q,u,r[k-1],not rev)
        clear(s,q,u,False);aux()
        if rev:
            middle();drop(i,z);keep=j
        else:
            swap();drop(i-1,j);keep=z
    assert keep is None
    price['diagonal']+=s.t_count()-start

def solve_gates(s,w,reverse):
    old=(s.hmr_targets.copy(),s.hmr_paid.copy())
    price=Counter();t=s.t_count()
    rows=[w[36:70:2],w[37:70:2]]
    steps=arrange(w)
    four.initial(s,w[:36:2],w[1:36:2],False)
    a=s.t_count()
    debts={}
    for u,c,pr in steps:clock(s,u,c,pr,rows,False,reverse,price,debts)
    full_diag(s,steps,rows,reverse,price)
    for u,c,pr in reversed(steps):clock(s,u,c,pr,rows,True,reverse,price,debts)
    assert not debts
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
    from all_patterns import histories
    px,py,ph=histories()
    extra=gate_test(px,py,solve_gates)
    for key in ('peak_Q','forward_T','return_T','forward_ledger','return_ledger'):assert ans[key]==extra[key]
    if quick:return
    base=read(ROOT10/'receipts'/'common.json')['VERIFIED']
    assert base['cohorts']==json.loads(json.dumps(c))
    for k in ('rows','input_sha','output_sha'):assert ans[k]==base['physical'][k]
    diff=sum(base['physical'][k]-ans[k] for k in ('forward_T','return_T'))
    print('VERIFIED same ports',diff,flush=True)
    finish10('carry17',dict(cohorts=c,physical=ans,local_drop_T=diff,histories=ph,synthetic=extra,
           scope='One scalar division per diagonal entry even for doubles. Signs reimbursed at the next visit of the same pivot.'),
           dict(build=False,net_saving=None,new_score=None,missing=['long gaps','tape production','global qualification']))
if __name__=='__main__':main()
