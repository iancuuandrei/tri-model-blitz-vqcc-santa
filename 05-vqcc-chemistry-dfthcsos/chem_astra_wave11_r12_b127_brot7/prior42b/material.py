# SPDX-License-Identifier: Apache-2.0
"""Create a linear cache and emit clean full-XOR operations. The two
canonical subspaces are outputs of discovery. No file supplies a basis."""
from planes import *
def canonical(rows):
    B=span(rows);result={}
    for j in sorted(B):
        x=B[j][0]
        for i,y in result.items():
            if x>>i&1:x^=y
        result[j]=x
    return list(result.values())
def cache(V,seed):
    # Constant, 11 address bits, 11 nonlinear low directions, and 68 or
    # 69 high directions. Build directly in the requested hyperplane.
    rng=Random(seed+19661)
    q={128:ALL,**dict(enumerate(ADDR))}
    gates=[]
    def create(a,b):
        x=mul(a,[q.get(i,0)for i in range(129)])
        y=mul(b,[q.get(i,0)for i in range(129)])
        i=46+len(gates);q[i]=x&y
        gates.append((a,b,x,y))
    ids={1<<j:j for j in range(4)}
    for m in sorted(range(1,16),key=int.bit_count):
        if m in ids:continue
        ids[m]=46+len(gates)
        create(1<<ids[m&-m],1<<ids[m&(m-1)])
    hs=HB.copy();hq=list(range(4,11));B=span(hs)
    while len(hs)<76-int(V!=0):
        for it in range(1200):
            a,b=rng.getrandbits(len(hs)),rng.getrandbits(len(hs))
            x,y=mul(a,hs),mul(b,hs)
            if odd(x&y&V) or add(B,x&y,0)!=None:continue
            u,v=[sum(1<<hq[j] for j in bits(m)) for m in [a,b]]
            hq.append(len(gates)+46)
            create(u,v);hs.append(x&y);break
        else:raise ValueError('stalled cache')
    assert all(not odd(x&V) for x in hs)
    return q,gates
def encode(w,rec,path,save=True):
    k=rec['k'];V=rec['projection'];q,G=cache(V,rec['seed'])
    n=len(G);lines=['plan 1','sel 11','words 5 7',f'scratch {n}']
    for i,(a,b,_,__) in enumerate(G):lines.append(fmt(a,b,i+46))
    B={}
    for j,x in q.items():assert add(B,x,1<<j) is None
    R=targets(w,k);U0=[]
    for y,z,h,g,f in rec['terms']:
        # A rank-one term may use a zero low part. Pure offsets are
        # deliberately recovered only after all product fans are known.
        x=lift(g<<1)^low(y<<1);v=lift(h<<1)^low(z<<1)
        if not f or not x or not v:continue
        a,b=solve(B,x),solve(B,v)
        assert a!=None and b!=None
        if a==b:continue
        j=next(bits(f))
        lines.append(fmt(a,b,11+j,(f^(1<<j))<<11))
        for i in bits(f):R[i]^=x&v
        U0.append(x&v)
    for i,r in enumerate(R):
        m=solve(B,r)
        assert m!=None,(k,i,'residual')
        if m:lines.append('l '+str(11+i)+(' ~' if m>>128 else '')+' = '+' '.join(str(j) for j in bits(m&((1<<128)-1))))
    lines.extend('e '+str(j) for j in range(46+n-1,45,-1))
    path.write_text('\n'.join(lines)+'\n')
    C=canonical(q.values());S=canonical(C+U0)
    if save:
        spaces=dict(k=k,projection=hex((V<<1)|odd(V)),cache=list(map(hex,C)),augmented=list(map(hex,S)))
        path.with_suffix('.basis.json').write_text(json.dumps(spaces)+'\n')
    return dict(k=k,cache=n,planes=len(U0),ccx=n+len(U0),dimensions=[len(C),len(S)])
def compile_folder(folder):
    base=Path(folder)
    w=np.load(base/'factor.npz')['angle_words']
    rows=[]
    for f in sorted(base.glob('cover*.json')):
        r=json.loads(f.read_text());k=r['k']
        row=encode(w,r,base/f'angle_k_{k}.plan')
        print(row,flush=True);rows.append(row)
    print(sum(r['ccx']for r in rows))
    (base/'counts.json').write_text(json.dumps(rows,indent=2)+'\n')
if __name__=='__main__':compile_folder(sys.argv[1])
