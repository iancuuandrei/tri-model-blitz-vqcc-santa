# SPDX-License-Identifier: Apache-2.0
"""Compress both discarded columns into incoming carries. Measure a real
reversible circuit for the low 6 bits of L+floor((Qsquare+1)/2), plus
an optional overflow bit. No cubic and no reconstruction of high T.
"""
from short_square import *
from logic import evaluate
def build(n):
    c=core.Tape(35);c.reclaim(range(22,29))
    c.tag('COMPRESSED')
    y=list(range(6))+c.alloc(n-6);r=list(range(35))
    z=[None]+list(range(6,20))[::-1]
    truth=1<<35
    def parity(a):return [i for i in r if (a>>i)&1]
    def lin(target,mask):
        if mask&truth:c.x(target)
        for k in parity(mask):c.cx(k,target)
    def maj(a,b,d=0):
        # C = d XOR ((a XOR d) AND (b XOR d)).
        w=c.alloc()[0];start=len(c.ops)
        a^=d;b^=d
        def term(x,y):
            if a&truth:c.x(x)
            if b&truth:c.x(y)
            c.and_compute(x,y,w)
            if b&truth:c.x(y)
            if a&truth:c.x(x)
        evaluate(c,r,parity(a),parity(b),term)
        lin(w,d)
        return w,c.mirror(c.ops[start:])
    def erase(pair):
        w,undo=pair
        c.ops.extend(undo);c.free_([w])
    def at(i,j):return (1<<z[i])^(1<<z[j])^(truth if i==1 else 0)
    def row(i,cin):
        src=[]
        for e in range(n):
            j=14-i-e
            if j>i:
                c.cx(z[i],z[j])
                if i==1:c.x(z[j])
                src.append(z[j])
            else:src.append(None)
        core.plus(c,src,y,cin)
        for w in reversed(src):
            if w is not None:
                if i==1:c.x(w)
                c.cx(z[i],w)
    c.flip(y)
    # D = sum (Zi xor Zj)*2^(16-i-j). We need floor(D/4)+1.
    # B comprises the seven terms of weight 2, h the six terms of weight 1.
    B=[at(i,15-i)for i in range(1,8)];h=[at(i,16-i)for i in range(2,8)]
    def xor3(x):return x[0]^x[1]^x[2]
    first=xor3(B[:3]);second=xor3(B[3:6]);odd=first^second^B[6]
    for i,grp in zip([4,5,6],[B[:3],B[3:6],[first,second,B[6]]]):
        t=maj(*grp);row(i,t[0]);erase(t)
    row(3,core.ONE)
    a=maj(*h[:3]);b=maj(*h[3:])
    va=1<<a[0];vb=1<<b[0]
    t=maj(va,vb,odd);row(2,t[0]);erase(t)
    if n==7:
        c.cx(b[0],a[0]);erase(b)
    d=maj(xor3(h[:3]),xor3(h[3:]))
    t=maj(va^(0 if n==7 else vb)^odd,1<<d[0]);row(1,t[0]);erase(t)
    erase(d)
    if n==7:
        b=maj(*h[3:]);c.cx(b[0],a[0])
    erase(b);erase(a)
    c.flip(y)
    return c,y
def test(n):
    c,y=build(n)
    rev=c.rev(c.ops);t,q,_=formula(0)
    info=price(c);print(info,flush=True)
    total=0
    for start in range(-(1<<19),1<<19,65536):
        p=np.arange(start,start+65536,dtype=np.int64)
        s=core.K.Sim(len(p),35,seed=start+(1<<20))
        s.set_word(range(20),p)
        s.set_word(range(20,29),(p*617+37)&511)
        initial=s.q.copy();s.run(c.ops)
        observed=s.get_word(y)
        expect=((p&63)+((q[(p>>6)+8192]+1)>>1))&((1<<n)-1)
        ix=np.flatnonzero(observed!=expect)[:4]
        if len(ix):raise ValueError((p[ix],observed[ix],expect[ix]))
        assert np.array_equal(initial[6:29],s.q[6:29]) and not s.q[c.free].any()
        s.run(rev)
        assert np.array_equal(s.q,initial) and not s.sign.any();total+=len(p)
    info.update(width=n,checked=total,rows=[(z[-2],z[-1])for z in c.rows],
        scope='L + floor((square + 1)/2) modulo 2^n only. No signed cubic, no lift.')
    c.ops.extend(rev)
    path=HERE/('m6_0/low%d.kmx'%n)
    path.write_bytes(core.K.kmx_text(c,list(range(29))).encode())
    from audit_cost import count
    info['kmx_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    assert count(path)['expected']==info['products']
    print(info,flush=True)
    save('m6_0/compress%d.json'%n,info)
if __name__=='__main__':test(6);test(7)
