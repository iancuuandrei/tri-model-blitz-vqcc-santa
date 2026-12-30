# SPDX-License-Identifier: Apache-2.0
"""Single Sylvester row. High-end divisions share all reciprocal work with the denominator."""
from ghost import *
from dual_solver17 import gate_test

def product(s,r,src,dst,trans):
    # Simultaneous multiply-add or its transpose in the source.
    # Trailing zero coefficients do not require a separate evaluation.
    assert r and src and dst
    src=src[:len(dst)];r=r[:len(dst)]
    if len(r)==1 or len(src)==1 or len(dst)==1:
        for i,u in enumerate(r):
            for j,v in enumerate(src):
                if i+j>=len(dst):break
                if trans:xorprod(s,u,dst[i+j],v)
                else:xorprod(s,u,v,dst[i+j])
        return
    n=len(r)+len(src)-1
    assert len(dst)<=n
    for i,weights in enumerate(table(n)):
        w=weights[:len(dst)]
        if not any(w):continue
        x,clean=hold(s,r,powrow(i,len(r)))
        if trans:
            y,erase=hold(s,dst,w)
            ag.spread(s,x,y,src,powrow(i,len(src)))
        else:
            y,erase=hold(s,src,powrow(i,len(src)))
            ag.spread(s,x,y,dst,w)
        erase();clean()

def row(s,R,W,k,inv,up,rev):
    h=W[33:34] if k==17 else W[0:1] if k==0 else W[2*k-1:2*k+1]
    trans=up!=rev
    def head():
        if not up:scale(s,R[-1],inv,h[-1],not rev)
        if len(h)>1:
            if up:scale(s,R[-1],inv,h[0],not rev)
            if trans:xorprod(s,R[-2],h[0],h[-1])
            else:xorprod(s,R[-2],h[-1],h[0])
            if not up:scale(s,R[-1],inv,h[0],not rev)
        if up:scale(s,R[-1],inv,h[-1],not rev)
    def tail():
        if k:
            l=16 if k==17 else k-1
            product(s,R[:-1],h,W[l:l+k],trans)
    if not up:head();tail()
    else:tail();head()

def step(s,a,c,W,price,up,rev):
    k=len(c)-1
    def mark():
        if up:four.move_lead(s,c[-1],a[-1])
        else:four.move_lead(s,a[-1],c[-1])
    start=s.t_count()
    if not up:mark()
    inv=make(s,c[-1],False)
    t=s.t_count()
    row(s,c,W,k,inv,up,rev)
    row_T=s.t_count()-t
    price['row']+=row_T
    def low():
        if k:four.add_product(s,a[-2:],c[:-1],a[:-2])
    if not up:scale(s,c[-1],inv,a[-1],True)
    if up:
        low()
        scale(s,c[-1],inv,a[-2],False)
    if k:xorprod(s,a[-1],c[-2],a[-2])
    if not up:
        scale(s,c[-1],inv,a[-2],True)
        low()
    if up:scale(s,c[-1],inv,a[-1],False)
    clear(s,c[-1],inv,False)
    if up:mark()
    price['denominator']+=s.t_count()-start-row_T

def regroup(s,W,Q,back):
    # The leading quotient of the step using R_k vanishes exactly for k<s.
    f=s.alloc(1)
    for k in range(17,1,-1):
        def toggle():
            if k<17:zero(s,Q[k][1],f)
            zero(s,Q[k-1][1],f)
        toggle()
        pairs=permutation(k)
        for i,j in (reversed(pairs) if back else pairs):cswap(s,f,W[i],W[j])
        toggle()
    s.release(f)

def center(s,W,Q,up,rev):
    x,y,wings=schedule()
    if up:
        for l,h in zip(x,y[::-1]):s.swap(W[l],W[h])
    for name,i,j,k in (reversed(wings) if up else wings):
        product(s,Q[k],[W[a] for a in i],[W[b] for b in j],up!=rev)

def solve_gates(s,w,reverse):
    old=s.hmr_targets.copy(),s.hmr_paid.copy()
    price=Counter();first=s.t_count()
    A,B=w[0:36:2],w[1:36:2]
    W=w[36:70:2]+w[37:70:2]
    def swap():
        for x,y in zip(W[:17],W[17:]):s.swap(x,y)
    if reverse:swap()
    steps=four.wire_list(A,B,(1,)*17)
    Q={len(c)-1:a[-2:] for a,c,*_ in steps}
    def bill(name,fn,*args):
        t=s.t_count();fn(s,*args);price[name]+=s.t_count()-t
    def endpoint(up):
        inv=make(s,B[-1],False)
        if not up:scale(s,B[-1],inv,A[-1],True)
        for i,j in zip(B[:-1],A[:-1]):xorprod(s,A[-1],i,j)
        if up:scale(s,B[-1],inv,A[-1],False)
        row(s,B,W,17,inv,up,reverse)
        clear(s,B[-1],inv,False)
    t=s.t_count();endpoint(False);price['top']+=s.t_count()-t
    for a,c,*_ in steps:step(s,a,c,W,price,False,reverse)
    bill('align',regroup,W,Q,False)
    for up in (False,True):bill('center',center,W,Q,up,reverse)
    bill('align',regroup,W,Q,True)
    for a,c,*_ in reversed(steps):step(s,a,c,W,price,True,reverse)
    t=s.t_count();endpoint(True);price['top']+=s.t_count()-t
    if not reverse:swap()
    assert sum(price.values())==s.t_count()-first,(price,s.t_count()-first)
    assert (s.hmr_targets,s.hmr_paid)==old and s.live==852
    return dict(price)
def main():
    check7();fast='--fast' in sys.argv
    x,y,report=fixtures(fast)
    ans=gate_test(x,y,solve_gates)
    if fast:return
    control=read(ROOT11/'receipts'/'ghost.json')['VERIFIED']
    assert json.loads(json.dumps(report))==control['cohorts']
    assert control['src']==ans['input_sha'] and control['dst']==ans['output_sha']
    finish11('fold_gates',dict(cohorts=report,physical=ans,
       scope='Same 852 bits and all stops. Unit pivots only. Endpoint equivalent on nonzero roots. Not yet connected to the scan.'),
       dict(build=False,net_saving=None,new_score=None,missing=['degree jumps above one','input preparation and full integration']))
if __name__=='__main__':main()
