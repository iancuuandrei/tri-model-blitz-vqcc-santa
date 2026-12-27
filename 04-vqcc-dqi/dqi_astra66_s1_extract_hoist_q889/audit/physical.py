# SPDX-License-Identifier: Apache-2.0
"""Independent vectorized oracle for the 70 syndrome words, the 17 confluent nodes, and the S1 interval."""
import numpy as np
from functools import reduce
from pathlib import Path
import json
from runner import ce,ext,Builder,GF2Field,W
F=GF2Field(12)
log=np.array(F.log,dtype=np.int32);exp=np.array(F.exp,dtype=np.int32)
root=exp[(2048*log)%4095];root[0]=0
inv=exp[4095-log];inv[0]=0
def m(x,y):return np.where((x!=0)&(y!=0),exp[log[x]+log[y]],np.int32(0))
def k(x,y):
    a=x&4095;c=y&4095;d=y>>12;b=x>>12;t=m(a,c)
    return (t^m(2048,m(b,d)))|((m(a^b,c^d)^t)<<12)
def sqrt(x):
    y=root[x>>12]
    return (root[(x&4095)^m(2048,x>>12)]|(y<<12))
def kinv(x):
    a=x&4095;b=x>>12
    d=inv[m(a,a^b)^m(2048,m(b,b))]
    return m(a^b,d)|(m(b,d)<<12)
def view(x,a):
    return x^m(x>>12,2*ce.ORDER[a])
def kap(a):return ce._kappa(a)
def alpha(a):return 4096+2*ce.ORDER[a]
def direct(words,x,y,count):
    n=y;d=1;e=0
    for i in range(count):
        j=(i+1)//2
        q=k(x,x)^x^kap(j)
        h=words[i];v=(h&4095)^k(x,h>>12)
        rad=root[h>>12] if i&1 else root[h&4095]^k(x^root[kap(j)],root[h>>12])
        e=e^k(rad,n)
        if i%2==0:e=k(e,kinv(q))
        n,d=k(d^k(v,n),kinv(q)),n
    return n,d,e
def put(w,x):
    for i,a in enumerate(w):
        a.v=int.from_bytes(np.packbits((x>>i)&1,bitorder='little').tobytes(),'little')
def get(w,n):
    out=np.zeros(n,dtype=np.int32)
    for i,a in enumerate(w):
        out^=np.unpackbits(np.frombuffer(a.v.to_bytes((n+7)//8,'little'),np.uint8),bitorder='little')[:n].astype(np.int32)<<i
    return out
def syndromes(size,seed,edge=16):
    rng=np.random.default_rng(seed)
    # Every active position is different and every active residue nonzero.
    p=np.zeros((35,size),np.int32)
    for j in range(35):
        v=rng.integers(1,4096,size=size,dtype=np.int32)
        while True:
            dup=(p[:j]==v).any(axis=0)
            if not dup.any():break
            v[dup]=rng.integers(1,4096,size=dup.sum(),dtype=np.int32)
        p[j]=v
    weight=31+np.arange(size)%5
    mag=rng.integers(1,4096,(35,size),dtype=np.int32)
    mag[np.arange(35)[:,None]>=weight]=0
    # Interpolate two amplitudes to force a zero or one-bit offset at the
    # single node or the first pivot. Four columns suffice for the latter.
    ux=np.arange(4096,dtype=np.int32)
    u=m(ux,ux)
    for i in range(17):
        f=m(ux,ux)^ux^kap(i)
        u=m(u,f)
        if i:u=m(u,f)
    tab=[k(m(ux,u),kinv(ux^alpha(j))) for j in (0,1)]
    def dot(cols,z):return np.bitwise_xor.reduce(k(cols,z))
    for j in range(edge):
        cnt=2 if j%2==0 else 4
        pt=p[:,j];w=mag[:,j]
        tgt=0 if j%8<2 else 1<<((j//2-1)%24)
        if cnt==2:goals=[tgt]
        else:
            g=dot(tab[0][pt],w)
            # d + p(1)*Y1 = tgt, with d=1.
            goals=[g,int(k(kinv(view(kinv(g),1)),tgt^1))]
        rows=[]
        for t,goal in zip(tab,goals):
            r=t[pt[:cnt]].tolist()+[int(goal^dot(t[pt[cnt:]],w[cnt:]))]
            rows.extend([[v&4095 for v in r],[v>>12 for v in r]])
        for i in range(cnt):
            pos=next(i2 for i2 in range(i,cnt) if rows[i2][i])
            rows[i],rows[pos]=rows[pos],rows[i]
            z=F.invert(rows[i][i]);rows[i]=[F.mul(v,z) for v in rows[i]]
            for i2 in range(cnt):
                if i2!=i:
                    z=rows[i2][i]
                    rows[i2]=[v^F.mul(t,z) for v,t in zip(rows[i2],rows[i])]
        w[:cnt]=[r[-1] for r in rows]
        assert all(dot(t[pt],w)==goal for t,goal in zip(tab,goals))
    assert np.array_equal((mag!=0).sum(axis=0),weight)
    # Compute actual power sums. Public geometry is applied separately.
    sy=np.empty((70,size),np.int32)
    for j in range(70):
        z=exp[((j+1)*log[p])%4095]
        sy[j]=np.bitwise_xor.reduce(m(z,mag),axis=0)
    return sy
def geometry(sy):
    from tower_inverse import rows_from_columns
    # Independent evaluation of G and G' by Horner, including aliases at infinity.
    U=ce.confluent_U()
    size=sy.shape[1]
    result=np.zeros((35,size),np.int32)
    g=[np.zeros(size,np.int32) for i in range(len(U)-1)]
    for j in range(len(g)):
        for t in range(j+1,len(U)):
            if U[t]:g[j]^=m(sy[t-j-1],U[t])
    for a in range(17):
        x=alpha(a);v=0;dv=0
        for c in g[::-1]:
            dv=k(dv,x)^v;v=k(v,x)^c
        result[max(0,2*a-1)]=v
        if a:result[2*a]=sqrt(v^k(kap(0)^kap(a),dv))
    pi=1
    for j in ce.SLOT_NODE:pi=m(pi,inv[kap(j)])
    result[33]=g[0]|(root[m(pi,g[1]^m(inv[kap(0)],g[0]))]<<12)
    h0,h1=0,0
    for i,u in enumerate(U):
        if u:
            h0=h0^m(sy[i],u)
            h1=h1^m(sy[i+1],u)
    result[34]=h0|(root[h1^h0]<<12)
    return result
def first_two(raw):
    words=raw.copy();words[0]=kinv(raw[0])
    invalid=raw[0]==0
    for a in (1,2):
        j=2*a-1
        n,d,e=direct(words,alpha(a),raw[j],j)
        invalid|=n==0
        v=kinv(n)
        words[j]=view(k(d,v),a)
        y=k(e^k(raw[j+1],inv[kap(0)^kap(a)] if a==1 else m(inv[kap(0)^kap(a)],inv[kap(1)^kap(a)])),v)^root[words[j]>>12]
        t=kinv(y);words[j+1]=view(k(t,t),a)
    return words,invalid
def oracle(words,steps):
    want=words.copy()
    for a in range(3,17):
        e=direct(words,alpha(a),words[2*a-1],steps)[2]
        for j in range((steps+1)//2):e=k(e,kap(j)^kap(a))
        want[2*a]^=e
    pa=direct(words,0,words[33]&4095,steps)[2]
    for j in range((steps+1)//2,17):pa=k(pa,inv[kap(j)])
    assert np.all(pa<4096)
    want[33]^=pa<<12
    return want
def check_hoist(fn,words,steps,seed,reverse,negative=False):
    size=words.shape[1];b=Builder(size,seed)
    w=[b.alloc_qubits(24) for i in range(35)]
    carry=b.alloc_qubits(24);b.x(carry[0])
    ext.b=b;ext._pa_raw=(w[33][:12],w[33][12:])
    for reg,x in zip(w,words):put(reg,x)
    fn(ext,w[:33],carry,reverse)
    want=oracle(words,steps)
    diff=np.zeros(size,dtype=bool)
    for j,r in enumerate(w):diff|=get(r,size)!=want[j]
    diff|=get(carry,size)!=1
    assert b.num_allocated_qubits==864 and b.cb==0 and not b.stack
    result=dict(seed=seed,n=size,return_direction=reverse,peak=b.peak,T=b.T,
        value_errors=int(diff.sum()),scratch_errors=b.errors.bit_count(),phase_errors=b.phase.bit_count())
    print(fn.__name__,result,flush=True)
    if not negative:assert not (diff.any() or b.errors or b.phase)
    return result
if __name__=='__main__':
    import hoist5,parent55
    n=50160
    edge=160
    sy=syndromes(n,668895,edge)
    raw=geometry(sy);del sy
    words,bad=first_two(raw)
    print('physical fixtures',n,'singular among first pivots',int(bad.sum()),flush=True)
    trials=[]
    for i,func in enumerate((parent55.hoist_block5,hoist5.hoist_block5,hoist5.hoist_block5)):
        trials.append(check_hoist(func,words,4,77345+i,i==2))
    random_words=np.random.default_rng(907).integers(0,1<<24,(35,50064),dtype=np.int32)
    random_words[:,:4]=[0,4096,4095,16777215]
    trials.append(check_hoist(hoist5.hoist_block5,random_words,4,77435,False))
    (W/'hoist_checks.json').write_text(json.dumps(dict(seed=668895,n=n,forced=edge,
        weights={str(t):n//5 for t in range(31,36)},singular_pivots=int(bad.sum()),cases=trials),indent=2))
