# SPDX-License-Identifier: Apache-2.0
"""A run of r conditional zero words immediately behind the current clock.
Use them only on the branch that guarantees zero. No postselection.
"""
from stack import *

def code37(s,A,B,word):
    t={}
    def pair(i):
        if i<=10:
            nr.zero(s,A[i-1]+B[i-1],t[i],t.get(i-1))
        else:
            a=s.alloc(1)
            nr.zero(s,A[i-1],a,t[i-1])
            nr.zero(s,B[i-1],t[i],a)
            nr.zero(s,A[i-1],a,t[i-1]);s.release(a)
    for i in range(1,18):
        t[i]=s.alloc(1);pair(i)
        if i>=3:bitconst(s,word,(i-2)^(i-3),t[i])
    for i in range(17,0,-1):
        pair(i);s.release(t.pop(i))

def park_run(s,m,tape,nf,*,d):
    # Before clock m, [m+1,m+r] has zero high halves. On a bad step,
    # alpha_m=0, extending this run by one. On an ordinary step with
    # r>=2, the new run will need m..m+r-2. Move the current word
    # to m+2*floor(r/2), which is always in the two discarded slots.
    for j in range(2,nr.r_cap(m)+1,2):
        test=s.alloc(1)
        def flip():
            less(s,d,m-j,test)
            less(s,d,max(0,m-j-2),test)
        flip()
        act,close=nr.and_bit(s,nf,test)
        nr.cswap(s,act,tape[m][1],tape[m+j][1]);close()
        flip();s.release(test)

def shared_tail(s,m,b,c,f,bad,u,trans,*,tape):
    def exchange():
        for i,k in enumerate(u,1):
            if bad is None:ctrl,close=k,None
            else:ctrl,close=nr.and_bit(s,k,bad,inv_b=True)
            nr.cswap(s,ctrl,c[m-i],tape[m+i][1])
            if close:close()
    exchange()
    nr.quad.common(s,b,c,f,trans)
    exchange()
    if m<3:return
    # Only the exceptional digit needs the extra high coefficients.
    for j in range(nr.r_bad_cap(m)+1):
        if j:ctrl,close=nr.and_bit(s,bad,u[j-1])
        else:ctrl,close=bad,None
        z,finish=nr.mask(s,ctrl,b[m-j])
        off,width,plan=nr.qtail_slice_plan(2*m-3,m+j,m+j+1)
        rhs=f[2+off:2+off+width]
        for uv,vv,tv in plan:
            p,done=nr.hold(s,[z],vv)
            if trans:
                a,end=nr.hold(s,rhs,tv);nr.ag.spread(s,p,a,f[:2],uv)
            else:
                a,end=nr.hold(s,f[:2],uv);nr.ag.spread(s,p,a,rhs,tv)
            end();done()
        finish()
        if close:close()

def through(s,m,tag,q_wire,V,dst,nf,d,trans,*,tape):
    high=tag=='high';n=len(V);L=n-1
    rn=max(0,16-m) if high else nr.r_cap(m-1)
    first=max(int(high),L-rn) if nf is not None else n
    if trans or n-first<2:
        return stack_conv(s,m,tag,q_wire,V,dst,nf,d,trans)
    def exchange():
        for i in range(first,n):
            gap=n-i
            if gap==1:ctrl,close=nf,None
            else:
                test=s.alloc(1);less(s,d,m-gap,test)
                ctrl,close=nr.and_bit(s,nf,test)
            nr.cswap(s,ctrl,V[i],tape[m+gap][1])
            if close:
                close();less(s,d,m-gap,test);s.release(test)
    exchange()
    stack_conv(s,m,tag,q_wire,V,dst,None,d,False)
    exchange()

def queue_solver(s,w,reverse):
    return stack(s,w,reverse,tail=shared_tail,fold=partial(stack_middle,park=park_run,convolve=through),
                 park=park_run,wide=True,code=code37)

def main():
    check7()
    q='--fast' in sys.argv
    res=study(queue_solver,q,37)
    if q:return
    a=res['reference_gates'];b=read(ROOT15/'receipts'/'stack.json')['VERIFIED']['reference_gates']
    for k in ('rows','input_sha','output_sha'):assert a[k]==b[k]
    assert a['peak_Q']<=889
    res['removed_T']=sum(b[k]-a[k] for k in ('forward_T','return_T'))
    assert res['removed_T']>0
    finish15('queue_fold',res)
if __name__=='__main__':main()
