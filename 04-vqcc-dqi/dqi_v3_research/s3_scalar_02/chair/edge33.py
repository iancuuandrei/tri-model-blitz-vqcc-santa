# SPDX-License-Identifier: Apache-2.0
"""Join the two border normalizations into the R33 short solve.
Adapted from #76 coupled.py and R09 dual_frame35 (Apache 2.0).
"""
from delay33 import *
df=model.df
def pair(s,B,H,q,U,A):
    start=s.t_count()
    _,forms,weights=g.tensor_gf4096_42()
    def wit(x,w):return [x[i] for i in taps(w)]
    for h,(a,b) in enumerate(forms):
        c,e=weights[2*h:2*h+2]
        for x,t,y in zip(B,U,A,strict=True):
            cell(s,x,a,b,wit(t,c^e)+wit(y,c^e))
            for z,k in [(H,t),(q,y)]:
                cell(s,x+z,a^(b<<12),b^(a<<12),wit(k,c))
                cell(s,x+z,a^((a^b)<<12),b^(b<<12),wit(k,e))
                for i in wit(z,b):
                    for j in wit(k,e):s.cx(i,j)
        for word,rows in ((H,U),(q,A)):
            cell(s,word,a,b,[qbit for row in rows for qbit in wit(row,c^e)])
    assert s.t_count()-start==1218
def entry(s,w,back):
    # Both quotients use B[17]. The initial shift gamma and the top
    # digit T are independent targets, and all 17 factors are common.
    if not back:df.sqrt_words(s,w)
    A=w[:36:2];B=w[1:36:2];U=w[36:70:2];H=w[70]
    d=B[17];v=df.make(s,d,False)
    if not back:
        for x in [A[17],H]:df.scale(s,d,v,x,True)
    pair(s,B[:-1],H,A[17],U,A[:-1])
    if back:
        for x in [H,A[17]]:df.scale(s,d,v,x,False)
    df.clear(s,d,v,False)
    if back:df.sqrt_words(s,w,True)
    s.check_clean()
def exit_side(s,w,back):
    # Gamma in A[17] must be undone before the triangular product.
    # B[17] is untouched. Its reciprocal feeds both operations.
    t=model.order(w);D=t[:36];payload=t[36:]
    A=D[::2];B=D[1::2]
    if back:df.sqrt_words(s,t)
    d=B[17];v=df.make(s,d,False)
    def den():
        if back:df.scale(s,d,v,A[17],True)
        for x,z in zip(B[:-1],A[:-1],strict=True):xorprod(s,A[17],x,z)
        if not back:df.scale(s,d,v,A[17],False)
    def last():
        for x,y in zip(A[1:],payload[1:34:2],strict=True):xorprod(s,x,y,payload[-1])
    if not back:den();last()
    df.triangle(s,D[::-1][1:],payload[:34],1,back,(d,v))
    if back:last();den()
    df.clear(s,d,v,False)
    if not back:df.sqrt_words(s,t,True)
    s.check_clean()
def program(s,w,rev):
    steps=model.arrange(w);Y=[w[36:70:2],w[37:70:2]]
    price=Counter();t=s.t_count()
    def pay(key,f,*args):
        start=s.t_count();f(s,*args);price[key]+=s.t_count()-start
    if rev:pay('dual',exit_side,w,True)
    else:pay('primal',entry,w,False)
    for a,c,pr in steps:clock(s,a,c,pr,Y,False,rev,price)
    pay('center',center,steps,Y,rev)
    for a,c,pr in reversed(steps):clock(s,a,c,pr,Y,True,rev,price)
    if rev:pay('primal',entry,w,True)
    else:pay('dual',exit_side,w,False)
    assert s.t_count()-t==sum(price.values())
    return dict(price)
if __name__=='__main__':
    quick='--fast' in sys.argv
    v=run(*inputs(quick),program)
    prev=read(HERE/'receipts/delay.json')['VERIFIED']
    v['relative_to_delay_T']=prev['total_T']-v['total_T']
    assert v['relative_to_delay_T']==2*(2*102+17*84-1218)==828
    if not quick:
        for k in ('rows','peak_Q','source_sha','result_sha'):assert v[k]==prev[k]
    write_result('edge',v,scope='Shared opening and outlet of the unshifted degree-1/2 scalar branch. The #76 border already uses the paired kernel.')
