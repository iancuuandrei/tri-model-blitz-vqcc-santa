# SPDX-License-Identifier: Apache-2.0
"""Two successive scalar steps jointly update two RHS. The first step
handles the two top positions. At the second, both low rows are live.
The exceptional degree-2 rotation is handled without external metadata.
"""
from scalar import *
# (linear form on the two taps of each of two payloads, divisor
# rows at two positions, and output fan). GF(2) Strassen masks.
terms=((9,9,9),(12,1,12),(1,10,10),(8,5,5),(3,8,3),(5,3,8),(10,12,1))
def bilinear(s,H,X,Y,tr):
    def pivot(regs,m):
        r=[regs[i] for i in range(4) if m>>i&1]
        for x in r[1:]:add(s,x,r[0])
        return r[0]
    def fan(regs,m):
        r=[regs[i] for i in range(4) if m>>i&1]
        for x in r[1:]:add(s,r[0],x)
        return r[0]
    for a,b,w in terms:
        if tr:
            u=pivot(Y,w);v=pivot(X,b);t=fan(H,a)
            xorprod(s,u,v,t)
            fan(H,a);pivot(Y,w);pivot(X,b)
        else:
            u=pivot(H,a);v=pivot(X,b);t=fan(Y,w)
            xorprod(s,u,v,t)
            fan(Y,w);pivot(H,a);pivot(X,b)
def switch_pair(s,a,c,z,r,t):
    # At the second clock the old divisor is a for a normal step.
    # After an exceptional first clock, the old divisor is X*c.
    k=len(c)
    assert t-r>1 and len(s.spare)==22
    tmp=s.alloc(22)
    record=[]
    for j,d in ((r,tmp[:12]),(t,tmp[12:])):
        for bit,w in enumerate(d):
            lo=a[k-j][bit]
            hi=c[k-j][bit] if j else None
            s.cx(lo,w)
            if hi is not None:s.cx(lo,hi)
            s.ccx(z,hi if hi is not None else lo,w)
            if hi is not None:s.cx(lo,hi)
            record.append((lo,hi))
    # One product instead of two per bit by holding lo+hi on hi.
    l=a[k-t][10:];h=c[k-t][10:]
    cswap(s,z,l,h)
    def end():
        cswap(s,z,l,h)
        debts=s.hmr(tmp)
        for (lo,hi),m in zip(record,debts,strict=True):
            s.pay_z(m,lo);s.pay_cz(m,z,lo)
            if hi is not None:s.pay_cz(m,z,hi)
        s.settle(debts)
    return [tmp[:12],tmp[12:]+l,c[k-1-r],c[k-1-t]],end
def joint_rows(s,a,c,Y,tr):
    k=len(c)
    def single(j):
        for v in Y:
            x=c[k-1-j]
            if tr:xorprod(s,x,v[j],v[k-1])
            else:xorprod(s,x,v[k-1],v[j])
    if k<=5:
        for i in range(k-1):single(i)
        return
    if k%2:
        # The second row's high input has to see this update first.
        single(k-2);single(k-3);return
    single(k-2)
    h=(k-2)//2
    z=mark(s,a[0])
    H=[v[b] for v in Y for b in (k,k-1)]
    for i in range(h):
        r,t=i,i+h
        X,end=switch_pair(s,a,c,z,r,t)
        bilinear(s,H,X,[v[b] for v in Y for b in (r,t)],tr)
        end()
    drop(s,a[0],z)
def joint(s,w,rev):return program(s,w,rev,joint_rows)
def validate():
    # Exhaustive block truth tests on binary basis inputs include transpose.
    for a in range(4):
        for b in range(4):
            expected=(1<<(2*(a//2)+b%2)) if a%2==b//2 else 0
            got=0
            for u,v,w in terms:
                if u>>a&1 and v>>b&1:got^=w
            assert got==expected
            for w in range(4):
                z=0
                for l,r,k in terms:
                    if k>>w&1 and r>>b&1:z^=l
                assert (z>>a&1)==(expected>>w&1)
if __name__=='__main__':
    validate()
    quick='--fast' in sys.argv
    x,y=inputs(quick)
    v=run(x,y,joint)
    ref=read(ROOT/'receipts/scalar.json')['VERIFIED']
    v['saved_T']=ref['total_T']-v['total_T']
    if not quick:
        for k in ('rows','peak_Q','source_sha','result_sha'):assert v[k]==ref[k]
    print('VERIFIED saving',v['saved_T'],flush=True)
    save('fused_s17',v,dict(scope='Both directions of scalar S3, controls and 13 spectator wires. Supported gap sizes 1 and 2.'))
