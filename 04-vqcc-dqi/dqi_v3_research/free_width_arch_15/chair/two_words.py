# SPDX-License-Identifier: Apache-2.0
"""Stream a two-word product on the high side in one field register.
At even Q indices use the three evaluations 0,1,infinity. The two
independent masks are never materialized together.
"""
from queue_fold import *

def pairs(s,m,b,c,f,bad,u,trans,*,tape):
    def exchange():
        for i,k in enumerate(u,1):
            if bad is None:ctrl,close=k,None
            else:ctrl,close=nr.and_bit(s,k,bad,inv_b=True)
            nr.cswap(s,ctrl,c[m-i],tape[m+i][1])
            if close:close()
    exchange();nr.quad.common(s,b,c,f,trans);exchange()
    if m<3:return
    def ctrl(j):
        if j:return nr.and_bit(s,bad,u[j-1])
        return bad,None
    def use(z,uv,tv,rhs):
        if trans:
            a,end=nr.hold(s,rhs,tv);nr.ag.spread(s,z,a,f[:2],uv)
        else:
            a,end=nr.hold(s,f[:2],uv);nr.ag.spread(s,z,a,rhs,tv)
        end()
    j=0;n=1+nr.r_bad_cap(m)
    while j<n:
        lo=m+j
        if lo%2 or j+1==n:
            x,cx=ctrl(j)
            z,finish=nr.mask(s,x,b[m-j])
            off,width,plan=nr.qtail_slice_plan(2*m-3,lo,lo+1)
            for uv,vv,tv in plan:
                p,done=nr.hold(s,[z],vv)
                use(p,uv,tv,f[2+off:2+off+width]);done()
            finish()
            if cx:cx()
            j+=1
        else:
            rhs=f[lo:lo+3];assert len(rhs)==3
            x,cx=ctrl(j);y,cy=ctrl(j+1)
            z,finish=nr.mask(s,y,b[m-j-1])
            use(z,(0,1),(2048,0,1),rhs)
            nr.cadd(s,x,b[m-j],z)
            use(z,(1,1),(0,1,0),rhs)
            nr.cadd(s,y,b[m-j-1],z)
            use(z,(1,0),(1,1,0),rhs)
            # Value is now x*B[m-j]. Pay that actual value, not the
            # y*B[m-j-1] initially used to open this temporary word.
            ids=s.hmr(z)
            for mid,i in zip(ids,b[m-j]):s.pay_cz(mid,x,i)
            s.settle(ids)
            if cy:cy()
            if cx:cx()
            j+=2

def pair_solver(s,w,reverse):
    return stack(s,w,reverse,tail=pairs,fold=partial(stack_middle,park=park_run,convolve=through),
                 park=park_run,wide=True,code=code37)

def main():
    check7()
    q='--fast' in sys.argv
    res=study(pair_solver,q,37)
    if q:return
    a=res['reference_gates'];b=read(ROOT15/'receipts'/'queue_fold.json')['VERIFIED']['reference_gates']
    for k in ('rows','input_sha','output_sha'):assert a[k]==b[k]
    assert a['peak_Q']<=889
    res['removed_T']=sum(b[k]-a[k] for k in ('forward_T','return_T'))
    res['pairs_per_pass']=sum((1+nr.r_bad_cap(m)-m%2)//2 for m in range(3,18))
    assert res['removed_T']==30*4*res['pairs_per_pass']
    finish15('two_words',res)
if __name__=='__main__':main()
