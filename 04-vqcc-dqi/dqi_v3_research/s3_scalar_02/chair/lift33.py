# SPDX-License-Identifier: Apache-2.0
"""Share the leading correction of a truncated linear product and use
one common variable basis across a linear and two constant multipliers.
Reuses only the explicitly named pure tables of source76, with a pinned digest.
"""
from port33 import *
import ast,types,itertools
j=model.four.j
ops=j.hold.__globals__['ops']
axpy=j.axpy
def mm(x,y):return int(mul(int(x),int(y)))
@cache
def table():
    path=LAB/'source76/polarized_gf16_kernels.py'
    assert digest(path)=='e254d08b6073311f1f0cb9a9c6d7aeb2c58c8ea308ff51bd9b3145face380ab2'
    a=ast.parse(path.read_text(encoding='utf-8-sig'))
    keep={'_bits','_mul16','_pow16','_invert_gf2_cols','_solve_gf2_system',
          'gf16_subfield_embedding','_gf16_leaf_tables','gf16_polarized_lift_data'}
    a.body=[t for t in a.body if (isinstance(t,ast.FunctionDef) and t.name in keep) or
            (isinstance(t,ast.Assign) and getattr(t.targets[0],'id',None)=='CROSS_GF16_5')]
    assert len(a.body)==len(keep)+1
    d=dict(F12=types.SimpleNamespace(mul=mm),cache=cache)
    exec(compile(a,str(path),'exec'),d)
    t=d['gf16_polarized_lift_data']()
    assert [len(t[k]) for k in ('cross_terms','g_cancel','u_cancel')]==[25,20,80]
    return t

def taps(m):
    while m:
        v=m&-m;yield v.bit_length()-1;m^=v
def scalar_self():
    # For each of five places strip the common factor's bits off the
    # five crossed terms. Four independent products span the constant tap.
    T=table();forms=T['cross_terms'];result=[];cols=[0]*12
    for p in range(0,25,5):
        orig=[(u&4095,v&4095,w) for u,v,w in forms[p:p+5]]
        def rows(u,v):
            return sum((((u>>i)&(v>>k)^(u>>k)&(v>>i))&1)<<ix
                     for ix,(i,k) in enumerate(itertools.combinations(range(12),2)))
        def span(pairs):
            d={0:0}
            for h,(u,v) in enumerate(pairs):
                r=rows(u,v)
                if r in d:continue
                d.update({q^r:b^(1<<h) for q,b in d.items()})
            return d
        fs={0}
        for u,v,w in orig:
            for z in [u,v]:fs|={x^z for x in fs}
        assert len(fs)==16
        pairs=[(u,v) for u,v,w in orig]
        outputs=[0]*66
        for u,v,w in orig:
            for h in taps(rows(u,v)):outputs[h]^=w
        target={0}
        for i in range(12):
            z=sum(((v>>i)&1)<<h for h,v in enumerate(outputs))
            target|={x^z for x in target}
        assert len(target)==16
        pairs=[];sx={0:0}
        for u,v in itertools.combinations(sorted(fs-{0}),2):
            q=rows(u,v)
            if q in target and q not in sx:
                pairs.append((u,v));sx=span(pairs)
        assert len(pairs)==4
        weights=[0]*4
        for i in range(12):
            z=sum(((v>>i)&1)<<h for h,v in enumerate(outputs))
            for h in taps(sx[z]):weights[h]^=1<<i
        extra=[(u,v,w) for (u,v),w in zip(pairs,weights,strict=True)]
        for u,v,w in orig+extra:
            for h in taps(u&v):cols[h]^=w
        result+=extra
    return tuple(result),tuple(cols)
scalar_self=cache(scalar_self)
@cache
def layout(m):
    assert 1<=m<=16
    # Include zero for every m. It kills the constant of the correction.
    pts=[0]+list(table()['pts'][:m-1])
    ix=[0]+list(table()['p_labels'][:m-1])
    p=np.asarray(pts,F.Z)
    V=np.ones((m,m+1),F.Z)
    for k in range(1,m+1):V[:,k]=mul(p,V[:,k-1])
    inv=F.invmat(V[:,:m])
    w=F.lin(inv,V[:,m:m+1])[:,0]
    assert w[0]==0 and (m==1 or w[1]!=0)
    eq(F.lin(V[:,:m],w[:,None]),V[:,m:m+1])
    return tuple(pts),tuple(ix),V[:,:m].tolist(),inv.tolist(),tuple(map(int,w))

def cell(s,reg,u,v,out):
    # A reversible pair of pivots and a CNOT fan. No allocated scratch.
    assert u and v and u!=v and out
    a=(u&-u).bit_length()-1
    toggle=(v>>a)&1
    if toggle:v^=u
    b=(v&-v).bit_length()-1
    assert a!=b
    moves=[(reg[i],reg[a]) for i in taps(u^(1<<a))]
    moves+=[(reg[i],reg[b]) for i in taps(v^(1<<b))]
    if toggle:moves.append((reg[a],reg[b]))
    moves += [(out[0],x) for x in out[1:]]
    for x,y in moves:s.cx(x,y)
    s.ccx(reg[a],reg[b],out[0])
    for x,y in reversed(moves):s.cx(x,y)
def fan(rows,words):
    return [r[i] for r,w in zip(rows,words,strict=True) for i in taps(w)]
def linear(s,reg,out,cols):
    for wire,w in zip(reg,cols,strict=True):
        for i in taps(w):s.cx(wire,out[i])
def mat(s,x,M):
    A=[row.copy() for row in M];steps=[]
    for i in range(len(x)):
        k=next(k for k in range(i,len(A)) if A[k][i])
        if i!=k:
            A[k],A[i]=A[i],A[k];steps.append(('swap',i,k))
        if A[i][i]!=1:
            v=int(iv[A[i][i]])
            A[i]=[mm(v,u) for u in A[i]]
            steps.append(('scale',i,v))
        for k,r in enumerate(A):
            if k!=i and r[i]:
                z=r[i];A[k]=[u^mm(v,z) for u,v in zip(r,A[i],strict=True)]
                steps.append(('add',i,k,z))
    assert np.array_equal(A,np.eye(len(x),dtype=F.Z))
    # M is the inverse of the elimination sequence on identity.
    for a,i,k,*z in reversed(steps):
        if a=='swap':s.swap(x[i],x[k])
        elif a=='scale':s.apply_linear(x[i],ops(k)[::-1])
        else:axpy(s,x[i],x[k],z[0])
def common(s,a,c,Y):
    m=len(c)-1
    pts,ix,V,R,w=layout(m)
    T=table()
    short,cols=scalar_self()
    q=a[1]+a[0];g=c[:0:-1];heads=[r[m] for r in Y]
    rows=[a[:1:-1]]+[r[:m] for r in Y]
    assert len({b for arr in [*rows,g,[q,*heads]] for word in arr for b in word})==12*(4*m+4)
    start=s.t_count()
    for r in rows:mat(s,r,V)
    # The self terms of the two constant fields are identical at all m
    # points. Pay each of them once, independent of the block length.
    for i,p in enumerate(ix):linear(s,q,rows[0][i],T['u_lin_cols_by_p'][p])
    for u,v,out in T['u_cancel']:
        wr=fan(rows[0],[out[x] for x in ix])
        if wr:cell(s,q,u,v,wr)
    for h,row in zip(heads,rows[1:],strict=True):
        for x in row:linear(s,h,x,cols)
        for u,v,w in short:cell(s,h,u,v,fan(row,[w]*m))
    for i,t in enumerate(pts):
        x,end=j.hold(s,g,V[i]);out=[r[i] for r in rows]
        for z in out:linear(s,x,z,T['g_lin_cols'])
        for u,v,w in T['g_cancel']:cell(s,x,u,v,fan(out,[w]*3))
        axpy(s,a[0],a[1],t)
        for h,z in zip([a[1],*heads],out,strict=True):
            for u,v,w in T['cross_terms']:cell(s,h+x,u,v,[z[d] for d in taps(w)])
        axpy(s,a[0],a[1],t);end()
    for r in rows:mat(s,r,R)
    assert s.t_count()-start==95*m+120,(m,s.t_count()-start)
def correction(s,a,c):
    m=len(c)-1
    # At m=1, c[1] can temporarily store the old reciprocal. Its only
    # target is a[1] and the existing double-gap compensation stays valid.
    w=layout(m)[4]
    j.ag.spread(s,a[0],c[1],[a[1]]+a[:1:-1],[1,*w])
def trunc(s,a,c):
    m=len(c)-1
    if not m:return
    pts,ix,V,R,w=layout(m)
    for i,t in enumerate(pts):
        x,end=j.hold(s,c[:0:-1],V[i]);axpy(s,a[0],a[1],t)
        j.ag.spread(s,a[1],x,a[:1:-1],[r[i] for r in R])
        axpy(s,a[0],a[1],t);end()
if __name__=='__main__':
    print('VERIFIED',len(scalar_self()[0]),layout(16)[-1])
