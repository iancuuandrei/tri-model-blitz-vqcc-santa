# SPDX-License-Identifier: Apache-2.0
"""Round 2. Verify supplied tensors, direct embedding failures and one-pass wire bounds.
The sibling council file is parsed for its tensor builders only. Never run its suite.
"""
from field import *
from tensor_check import pivots,mat,red,exact
import ast,json,random,io,zipfile
from collections import Counter
import itertools,hashlib
NEON=OUT.parent/'scripts_neon'
def safe_funcs(path,names,extra):
    tree=ast.parse(path.read_text(encoding='utf-8-sig'))
    tree.body=[a for a in tree.body if isinstance(a,ast.FunctionDef) and a.name in names]
    assert set(a.name for a in tree.body)==names
    exec(compile(tree,str(path),'exec'),extra)
    return extra
def tensors():
    npath=NEON/'verify_all_breakthroughs.py'
    w16=next(ast.literal_eval(a.value)for a in ast.parse(npath.read_text(encoding='utf-8-sig')).body if isinstance(a,ast.Assign) and getattr(a.targets[0],'id',None)=='WRON16_12')
    w64,wl=[ [tuple(map(int,l.split())) for l in (NEON/m).read_text().splitlines() if len(l.split())==3] for m in ['gf64_wron_best.txt','gf24_wron_best2.txt']]
    assert [len(t) for t in (w16,w64,wl)]==[12,25,172]
    small=lambda x,y:mulmod(x,y,0x13)
    for n,ts,prod in [(4,w16,small),(6,w64,g),(24,wl,kref)]:
        wr=lambda a,b:prod(a,b)|(prod(prod(a,a),b)<<n)
        exact(ts,n,wr)
        if n<24:
            for a,b in itertools.product(range(1<<n),repeat=2):
                assert total(w for l,r,w in ts if dot(l,a) and dot(r,b))==wr(a,b)
    env=safe_funcs(npath,{'gf_mul','gf_pow','gf2_inv_cols','apply_rows','build_hensel_dual','build_gf16_9','build_gf64_15','search_12_over_16','search_24_over_64'},
        dict(mul12=f,mul24=k,mul6=g,sq6=lambda a:g(a,a),mul16=small,GF64_ELEMS=[0]+[ex[65*i] for i in range(63)],POLY12=0x1053,POLY4=19,POLY6=67,dot=dot))
    def dual(n,b,p,prod,search,leaf):
        projs,wt,count=env['build_hensel_dual'](n,b,p,prod,env[search])
        ts=[(lin(rows,l),lin(rows,r),wt(i,w))for i,rows in enumerate(projs)for l,r,w in env[leaf]()if wt(i,w)]
        m=(1<<n)-1
        exact(ts,2*n,lambda x,y:prod(x&m,y&m)|((prod(x>>n,y&m)^prod(x&m,y>>n))<<n))
        return ts
    d12=dual(12,4,19,f,'search_12_over_16','build_gf16_9')
    d24=dual(24,6,67,k,'search_24_over_64','build_gf64_15')
    assert [len(d12),len(d24)]==[99,225]
    return w16,w64,wl,d12,d24
def rank(rows):return len(pivots(rows))
def columns(n,fn,out):
    t=[fn(1<<i,1<<j) for i in range(n)for j in range(n)]
    return [sum((v>>b&1)<<i for i,v in enumerate(t))for b in range(out)]
def deficiency(space,n,fn,out):
    return rank([red(v,space)[0]for v in columns(n,fn,out)])
def lift(ts,basebits,sourcebits,pts,prod,subprod,basis,t):
    b=basebits;d=sourcebits//b
    tp=[1]
    for j in range(1,d):tp.append(prod(tp[-1],t))
    inv=invcols([prod(a,v)for a in tp for v in basis])
    def ev(z,p):
        if p is None:return z>>((d-1)*b)
        x=0
        for j in reversed(range(d)):x=subprod(x,p)^((z>>(j*b))&((1<<b)-1))
        return x
    def pull(u,p):return sum(dot(u,ev(z,p))<<j for j,z in enumerate(inv))
    return [(pull(l,p),pull(r,p),w) for p in pts for l,r,w in ts]
def cut(ts,n):
    # For any linear input subspace W of dimension t, count how many of the
    # form vectors can belong to W using distinct evaluation places.
    # d=n/b, 2d distinct projective places are independent by Vandermonde.
    b=6 if n==24 else 4
    d=n//b
    per=15 if n==24 else 9
    groups=[ts[j:j+per]for j in range(0,len(ts),per)]
    assert len(groups)==4*d-1
    # Without independence of the input rank-one matrices, a weight-span cut alone is unsound.
    assert rank(mat(l,r,2*n)for l,r,w in ts)==len(ts)
    assert all(len(set(r for l,r,w in group))==per for group in groups)
    assert all(rank(r for l,r,w in group)==b for group in groups)
    # Any 2d input blocks span 2n. Any 2d output blocks span 2n since a
    # coefficient combination supported there vanishing mod m(t)^2
    # has the complementary 2d-1 evaluation zeros. Degree <=4d-2.
    checks=0
    for blocks in itertools.combinations(groups,2*d):
        assert rank(t[1] for group in blocks for t in group)==2*n
        assert rank(t[2] for group in blocks for t in group)==2*n
        checks+=1
    # Each nonzero output functional and each nonzero right input variation has
    # support in at least 2d places. At the LAST point where right span first
    # falls, the past must therefore have dimension >=2d (a weak bound).
    # Stronger: independent full groups force ambient rank after any half-cut.
    answer={}
    for col in (1,2):
        values=[x[col]for x in groups[0]]
        maxcount=[0]*(b+1)
        for t in range(1<<per):
            wt=t.bit_count()
            if wt<=maxcount[0]: continue
            r=rank([v for j,v in enumerate(values) if t>>j&1])
            maxcount[r]=max(maxcount[r],wt)
        # Blocks have the same maximum counts at every rank (assert via
        # invertible equivalence of the ordered leaf columns).
        for grp in groups:
            assert rank([x[col] for x in grp])==b
            assert rank([x[col]|(v<<(2*n))for x,v in zip(grp,values)])==b
        # Lower bound on dimension of any subset of K vectors from all blocks.
        # Its largest 2d block-ranks add. DP enumerates all rank profiles.
        def bound(K):
            low=2*n
            for profile in itertools.combinations_with_replacement(range(b+1),len(groups)):
                if sum(maxcount[x] for x in profile)>=K:
                    low=min(low,sum(profile[-2*d:]))
            return low
        answer['input' if col==1 else 'output']=dict(max_per_rank=maxcount,
                min_half_rank=bound((len(ts)+(col==2))//2))
    # At any split within a leaf, either its processed weight vectors or its
    # remaining right forms span the full leaf. Otherwise a nonzero right
    # direction kills the future and has a nonzero output annihilator, contrary
    # to the leaf being field multiplication. Also enumerate every split.
    g0=groups[0]
    for m in range(1<<per):
        assert (rank(w for i,(l,r,w) in enumerate(g0)if m>>i&1)==b or
                rank(r for i,(l,r,w) in enumerate(g0)if not(m>>i&1))==b)
    answer['leaf_splits']=1<<per
    # Of 4d-1 places, at least 2d are full on the same side.
    # This forces one side to have dimension 2n, even when the visits interleave.
    peak=2*n+min(answer['input']['min_half_rank'],answer['output']['min_half_rank'])
    answer.update(groups=len(groups),checked_subsets=checks,min_midpoint=peak,scratch_lower=peak-2*n)
    return answer
def twist_collision(c):
    # Find two independent zeros of x -> psi_c(x) + t x.
    # This gives a trace-contraction rank at most 22 for physical B, whereas
    # every nonzero contraction of the ordinary Wronskian has rank >= 23.
    psi=lambda x:k(x,x)^f(c,k(x,x)>>12)
    seen={}
    for x in [1]+list(range(4096,8192)):
        t=k(psi(x),ki(x))
        l,h=khalf(t)
        slope=f(l,fi(h))if h else -1
        if slope in seen:
            y,u=seen[slope]
            ratio=k(t,ki(u));assert ratio and ratio<4096
            yy=ks(y,ratio)
            assert yy and x!=yy and psi(yy)==k(t,yy) and psi(x)==k(t,x)
            dim=rank(psi(1<<j)^k(t,1<<j)for j in range(24))
            assert dim<=22
            return [x,yy,t,dim]
        seen[slope]=x,t
    raise AssertionError(c)
def run():
    t16,t64,w24,d12,d24=tensors()
    # Equality of tensors under arbitrary output recombination of *these* controls.
    space=pivots(mat(l,r,24)for l,r,w in w24)
    ds=pivots(mat(l,r,24)for l,r,w in d12)
    dt=pivots(mat(l,r,48)for l,r,w in d24)
    with zipfile.ZipFile(BASE/'evidence.zip') as e:
        order=json.loads(e.read('release/stack/placement.json'))['order']
        census=json.loads(e.read('receipts/multiplication-sites-19.json'))['total']
    unaligned=[(a,b)for a in range(1,7)for b in range(a)if (a<3 or b>=2)]
    assert len(unaligned)*2==census['jointB']==26
    bb=[]
    for a,b in unaligned:
        c=ka(2*order[a])^ka(2*order[b])
        op=lambda x,y:k(x,y)|(k(k(x,x)^f(c,k(x,x)>>12),y)<<24)
        diff=deficiency(space,24,op,48)
        assert diff>0 and op(4096,1)!=4096|(k(4096,4096)<<24)
        bb.append([a,b,c,diff,*twist_collision(c)])
    # Small tower projections.
    g4=next(x for x in range(2,4096)if sq(sq(x))^x==1)
    sub4=[powf(g4,i)for i in range(4)]
    p16=lift(t16,4,12,[0,1,2,3,None],f,lambda x,y:mulmod(x,y,19),sub4,2)
    p64=lift(t64,6,12,[0,1,None],f,g,base,theta)
    wp=lambda x,y:f(x,y)|(f(sq(x),y)<<12)
    full=lift(t16,4,12,[*range(16),None],f,lambda x,y:mulmod(x,y,19),sub4,2)
    place=[[mat(l,r,12) for l,r,w in full[12*i:12*(i+1)]] for i in range(17)]
    target=columns(12,wp,24)
    def extend(basis,newrows):
        p=basis.copy()
        for v in newrows:
            while v:
                i=v.bit_length()-1
                if i not in p:p[i]=v;break
                v^=p[i]
        return p
    def sweep(start,levels,p):
        if not levels:
            return Counter([len(extend(p,target))-len(p)])
        res=Counter()
        for i in range(start,len(place)-levels+1):
            res.update(sweep(i+1,levels-1,extend(p,place[i])))
        return res
    five_lifts=sweep(0,5,{})
    assert sum(five_lifts.values())==6188 and 0 not in five_lifts
    little={}
    for tag,terms in [('5x12',p16),('3x25',p64)]:
        row=pivots(mat(a,b,12) for a,b,w in terms)
        little[tag]=dict(rank=len(row),missing=deficiency(row,12,wp,24))
    # Row projection costs in a fixed dual tensor. Constant-second argument
    # restrictions use (y,0), never infer a reduction by counting outputs only.
    def project(terms,n,fn):
        mask=(1<<n)-1
        comp={}
        for a,b,w in terms:
            x=sum(dot(a,fn(1<<i))<<i for i in range(n))
            y=b&mask
            if x and y:comp[x,y]=comp.get((x,y),0)^w
        return sum(bool(w) for w in comp.values())
    grouped={str(n):project(ts,n,lambda x:x|(prod(x,x)<<n)) for n,ts,prod in [(12,d12,f),(24,d24,k)]}
    # Replacing 99 gates in ordinary GF(2^24) by the 99-term dual tensor is invalid.
    plain=deficiency(ds,24,k,24)
    high=deficiency(ds,24,lambda x,y:f(x>>12,y>>12),12)
    assert plain and high
    extra=deficiency(dt,48,lambda x,y:k(x>>24,y>>24),24)
    assert extra
    # For fixed left/right inputs, extra=a*v is outside the output span.
    # Find number of independent trace coordinates still needed at all seven ordinary cells.
    snd=[x for x in columns(48,lambda x,y:k(x>>24,y>>24),24)]
    assert rank(snd)==24
    return dict(verified=[256,4096,576,576,2304],sizes=list(map(len,[t16,t64,w24,d12,d24])),
                files={x:hashlib.sha256((NEON/x).read_bytes()).hexdigest()for x in ('verify_all_breakthroughs.py','gf64_wron_best.txt','gf24_wron_best2.txt')},
                jb_coordinates=bb,all_five_lifts=five_lifts,wr_lifts=little,projected_wronskian_cost=grouped,
                dual12_missing_extension=plain,dual12_missing_high=high,dual24_missing_av=extra,
                dual12_cut=cut(d12,12),dual24_cut=cut(d24,24))
if __name__=='__main__':print(json.dumps(run(),indent=2))

