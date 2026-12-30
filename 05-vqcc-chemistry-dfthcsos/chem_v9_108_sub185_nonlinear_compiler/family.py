# SPDX-License-Identifier: Apache-2.0
"""A complete co-designed 15-XOR circuit family. The data are a resource
fixture derived from #100; no new DF-THC fit is claimed."""
from codesign import *

def leader(A,k,coords,K):
    p,n=source(A,k);rows=tensor(p^n);H=(A+15)//16;g=factor(rows)
    assert len(g) in (16,30)
    low=set(coords)
    assert all(i&j!=i or i in low for i in range(1,16) for j in low)
    for seed in range(108,408):
        e=Emit();b=Banks(e,H,seed,static=True)
        b.fill(K-5,[])
        for j in range(5):
            if b.S.reduce(1<<j)[0]:
                prod=b.seek(goal=1<<j,trials=300)
                if prod is None:break
                b.create(prod,'one_body_bank')
        if any(b.S.reduce(1<<j)[0] for j in range(5)):continue
        b.fill(K,[])
        stencil=(1<<K)-1
        prefix=Lin((x&stencil,1<<q) for q,x in b.live.items())
        if len(prefix)==K:break
    else:raise ArithmeticError('prefix')
    def form(x):return prefix.solve(x&stencil)
    w,stack=wires(e,ALL if len(g)==30 else by_degree(i for i in M12 if i.bit_count()>1))
    data=[[0]*16 for r in rows]
    # The first four banks + the first 12 rows of bank 4 are the
    # one-body sector. Its missing monomials have independent fanouts.
    for j in range(5):
        for m in range(1,16 if j<4 else 12):
            if m in low:continue
            mask=sum(((r[m]>>j)&1)<<i for i,r in enumerate(rows))
            if mask:e.gate(w[m],b.S.solve(1<<j),mask<<11,'one_body')
            for i in each(mask):data[i][m]|=1<<j
    offsets=[r[0] for r in rows]
    for r,o in g:
        for i in range(0,len(coords),2):
            a,c=coords[i:i+2]
            U,V=form(r[a]),form(r[c])
            x,y=b.val(U),b.val(V)
            e.gate(U^w[c],V^w[a],o<<11,'writes')
            e.lin(w[a|c],o)
            accumulate(offsets,x&y,o)
            for lane in each(o):
                data[lane][a]^=x;data[lane][c]^=y;data[lane][0]^=x&y
    for j,x in enumerate(offsets):
        v=form(x);data[j][0]^=b.val(v);e.lin(v,1<<j)
    close(e,stack);b.finish([0]*35)
    d=decode(data,H)[:A]
    assert np.array_equal(d[:76],(p^n)[:76])
    return e,dict(active=len(g),low=coords,cache_dimension=K,seed=seed,
                     one_body_projection_errors=0),d

def family(A):
    coords,K=([1,2,3,4,5,8],65) if A==1501 else ([1,2,3,4,5,6,8,10],74)
    log=f'family_{A}.jsonl'
    done={json.loads(x)['name']:json.loads(x) for x in Path(log).read_text().splitlines()} if Path(log).exists() else {}
    u=np.zeros((A,5),np.uint8);table=[]
    for k in range(15):
        name=f'family_{A}_B{k:02d}'
        if k in [10,12,14]:
            e,m,a,b=design(A,k,M12,69)
            d=a^b
        else:e,m,d=leader(A,k,coords,K)
        v=u^d
        _,target=source(A,k)
        assert np.array_equal(v[:76],target[:76])
        m.update(original_batch_rows=int(np.sum(~(v[:1473]^target[:1473]).any(axis=1))),
                 original_batch_words=int(np.sum(v[:1473]==target[:1473])))
        if name not in done:
            def chain_member(_):return e,m
            run(name,chain_member,u,v,'projected N1final chain',log,{'batch':k})
        else:
            assert done[name]['delta_sha256']==sha(d.tobytes())
        u=v;table.append(u)
    words=np.hstack(table)
    with np.load(F100) as d:src=d['angle_words']
    assert np.array_equal(words[:76],src[:76])
    np.save(ROOT/f'family_{A}.npy',words)
    print(A,'exact whole rows among original',np.sum(~(words[:1473]^src).any(axis=1)),flush=True)
if __name__=='__main__':
    family(1588)
    family(1501)



