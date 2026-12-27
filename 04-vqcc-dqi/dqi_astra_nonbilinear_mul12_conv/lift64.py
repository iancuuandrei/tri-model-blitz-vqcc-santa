# SPDX-License-Identifier: Apache-2.0
"""Restrict a Frobenius-equivariant binary cover to the quadratic subfield, then lift."""
from tensor import *
from collections import Counter,defaultdict
import subprocess
from orbit_seeds import orbit,selector
E=orbit(130)
D=E+[mul(54,v) for v in E]
assert len(E)==6 and rank(D)==12 and pw(54,64)==54^1
def pack(L):return sum(x<<(8*i) for i,x in enumerate(L))
def unpack(m):return [(m>>(8*i))&63 for i in range(6)]
def flip(m):return pack(rows(unpack(m),6))
def block(a,b):return pack([b if a>>j&1 else 0 for j in range(6)])
def tr(v):return v>>11
def target(mu,X,Y):return pack([sum(tr(mul(mu,mul(x,y)))<<j for j,y in enumerate(Y)) for x in X])
def action(m,h):
    r=0
    for i in range(6):
        if h>>i&1:r^=pack([((u<<i)|(u>>(6-i)))&63 for u in (unpack(m)[-i:]+unpack(m)[:-i])])
    return r
def generate(swap=False):
    if swap:
        log=(ROOT/'search/cover-swap.log').read_text().splitlines()
        data=[tuple(map(int,ln.split()[1:])) for ln in log if ln.startswith('survivor ')]
    else:
        data=[tuple(map(int,ln.split())) for ln in (ROOT/'search/regular.in').read_text().splitlines()]
    targets=[];full=[]
    for a,b,mu,h in data:
        assert act(selector(orbit(a)),mu)==1 and act(selector(orbit(b)),mu)==h
        q=(h&63)^(h>>6);t=target(mu,E,E)
        assert q.bit_count() in ((2,4,5) if swap else (5,)) and rank(unpack(t))==6
        if (q,t) not in targets:targets.append((q,t))
        full.append((a,b,mu,h,targets.index((q,t))))
    assert len(full)==(240 if swap else 128)
    s=''.join(f'{j} {q} {t}\n' for j,(q,t) in enumerate(targets))
    out=subprocess.check_output([str(ROOT/'tmp/restrict64.exe')]+(['swap'] if swap else []),input=s,text=True)
    by=defaultdict(list);stats=Counter()
    for ln in out.splitlines():
        j,a,b,r,v=map(int,ln.split());q,t=targets[j]
        u=action(b,q&21)^action(flip(b),q&42) if swap else action(b,q)
        assert a^u==t and rank(unpack(a))==r and rank(unpack(b))==v
        by[j].append((a,b));stats[r,v]+=1
    print('survivors by rank',stats,'min',min(len(by[i]) for i in range(len(targets))),'max',max(len(by[i]) for i in range(len(targets))),flush=True)
    print('replicated over full seeds',sum(len(by[j]) for *_,j in full))
    return full,by
@cache
def cord(x):
    return red(gauss((v,1<<j) for j,v in enumerate(D)),x)
@cache
def pre(i):
    return tuple(cord(pw(x,1<<((12-i)%12))) for x in D)
def permute_to(q,L,R):
    # Applying q to the columns of the two argument maps.
    return pack([sum(dot(act(unpack(q),a),b)<<k for k,b in enumerate(R)) for a in L])
@cache
def correction_cols(h):
    # B00 feedthrough to block 01 of sum_i B(x^(2^-i),y^(2^-i)).
    shifts=[pre(i) for i in range(12) if h>>i&1]
    return tuple(add(permute_to(1<<(8*j+k),p[:6],[v&63 for v in p[6:]]) for p in shifts)
                 if k<6 else 0 for j in range(6) for k in range(8))
def effect(b,h):
    q=correction_cols(h)
    return add(q[8*j+k] for j,r in enumerate(unpack(b)) for k in range(6) if r>>k&1)
@cache
def columns(a):
    w=list(independent(unpack(flip(a))))
    assert len(w)==2
    return [block(u,1<<i) for u in w for i in range(6)]
@cache
def moved(a,h):
    return [action(v,h) for v in columns(a)]
def solve(off,h,a,b):
    # Parameterize all 6 columns of each mixed block in its fixed column space.
    hh=(h>>6)^(h&63); mat=columns(a)+moved(b,hh)
    basis={};kernel=[]
    for i,x in enumerate(mat):
        z=1<<i
        while x:
            p=x.bit_length()-1
            if p not in basis:basis[p]=x,z;break
            y,u=basis[p];x^=y;z^=u
        else:kernel.append(z)
    try:root=red(basis,off^effect(b,h))
    except ValueError:return []
    answer=[]
    for i in range(1<<len(kernel)):
        e=root^act(kernel,i)
        p=act(columns(a),e);q=act(columns(b),e>>12)
        assert p^action(q,hh)^effect(b,h)==off
        answer.append((p,q))
    return answer
def complete(top,right,left):
    # Each bottom row has a unique extension determined by its first six bits.
    section=gauss(zip(unpack(top),unpack(right)))
    assert len(section)==2
    v=tuple(x|(y<<6) for x,y in zip(unpack(top),unpack(right)))+tuple(x|(red(section,x)<<6) for x in unpack(left))
    assert rank(v)==2
    return v
def apply_full(v,h,swap=False):
    t=rows(v,12)
    return tuple(add(sum(dot(act(t if swap and i&1 else v,p[j]),p[k])<<k for k in range(12)) for i in range(12) if h>>i&1 for p in [pre(i)]) for j in range(12))
def split(v):
    return [pack([z>>k&63 for z in v[r:r+6]]) for r in (0,6) for k in (0,6)]
def trial(a,b,h,off,dualoff,whole,stats,checks=None):
    first=solve(off,h,a,b)
    stats['restricted_pairs']+=1
    if not first:return
    stats['possible_01']+=1
    last=solve(dualoff,h,flip(a),flip(b))
    if not last:return
    stats['possible_01_and_10']+=1
    stats['complete_pairs']+=len(first)*len(last)
    for x,y in first:
        for u,v in last:
            A=complete(a,x,flip(u));B=complete(b,y,flip(v))
            s=[z^w for z,w in zip(A,apply_full(B,h))]
            assert split(s)[:3]==split(whole)[:3]
            if checks is not None:checks.append(dict(A=A,B=B,residual=split(s)[3]^split(whole)[3]))
            if tuple(s)==tuple(whole):
                stats['matched']+=1
                yield A,B
def lifted_image(a,h):
    h0,h1=h&1365,h&2730
    r0,r1=(h0&63)^(h0>>6),(h1&63)^(h1>>6)
    at=flip(a)
    c0=effect(a,h0)^effect(at,h1)
    c1=effect(at,h0)^effect(a,h1)
    top=[x|(y<<48) for x,y in zip(moved(a,r0),moved(a,r1))]
    bottom=[x|(y<<48) for x,y in zip(moved(at,r1),moved(at,r0))]
    return c0,c1,top,bottom
def swap_trial(a,b,h,off,dualoff,whole,stats,checks=None,g=1):
    # The 01 and transposed 10 equations are now coupled. Each has 36 scalar rows.
    at=flip(a);bt=flip(b)
    a0,a1,x,z=lifted_image(a,g)
    b0,b1,y,w=lifted_image(b,h)
    c0=off^a0^b0;c1=dualoff^a1^b1
    mat=x+y+z+w
    basis={};kernel=[]
    for i,x in enumerate(mat):
        z=1<<i
        while x:
            p=x.bit_length()-1
            if p not in basis:basis[p]=x,z;break
            y,u=basis[p];x^=y;z^=u
        else:kernel.append(z)
    stats['restricted_pairs']+=1
    try:root=red(basis,c0|(c1<<48))
    except ValueError:return
    stats['possible_01_and_10']+=1;stats['complete_pairs']+=1<<len(kernel)
    for k in range(1<<len(kernel)):
        e=root^act(kernel,k)
        A=complete(a,act(columns(a),e),flip(act(columns(at),e>>24)))
        B=complete(b,act(columns(b),e>>12),flip(act(columns(bt),e>>36)))
        s=[z^w for z,w in zip(apply_full(A,g,True),apply_full(B,h,True))]
        assert split(s)[:3]==split(whole)[:3]
        if checks is not None:checks.append(dict(A=A,B=B,residual=split(s)[3]^split(whole)[3]))
        if tuple(s)==tuple(whole):
            stats['matched']+=1;yield A,B
def controls(full,swap):
    # Validate positive cases with known rank-two maps under the actual field action.
    import random
    rng=random.Random(304332)
    def randmap():
        while True:
            u,v,a,b=[rng.randrange(1,4096) for _ in range(4)]
            m=tuple((a if u>>i&1 else 0)^(b if v>>i&1 else 0) for i in range(12))
            if rank(unpack(split(m)[0]))==2:return m
    checked=0
    for h in sorted({s[3] for s in full}):
        for _ in range(3):
            A=randmap();B=randmap()
            whole=tuple(z^w for z,w in zip(A,apply_full(B,h,swap)))
            t,r,l,d=split(whole)
            a=split(A)[0];b=split(B)[0]
            q=(h>>6)^(h&63)
            assert t==a^(action(b,q&21)^action(flip(b),q&42) if swap else action(b,q))
            assert (A,B) in list((swap_trial if swap else trial)(a,b,h,r,flip(l),whole,Counter()))
            checked+=1
    return checked
def main(swap=False):
    full,by=generate(swap)
    assert all(rank(unpack(a))==rank(unpack(b))==2 for pairs in by.values() for a,b in pairs)
    n=controls(full,swap);print('positive controls',n,flush=True)
    witnesses=[];allcounts=Counter();detail=[]
    for w0,w1,mu,h,j in full:
        whole=tuple(sum(tr(mul(mu,mul(x,y)))<<k for k,y in enumerate(D)) for x in D)
        assert rank(whole)==12
        _,r,l,_=split(whole)
        st=Counter();checks=[]
        for a,b in by[j]:
            for A,B in (swap_trial if swap else trial)(a,b,h,r,flip(l),whole,st,checks):
                witnesses.append(dict(w0=w0,w1=w1,mu=mu,h=h,A=A,B=B))
        detail.append(dict(weights=[w0,w1],mu=mu,h=h,counts=dict(st),completions=checks))
        allcounts.update(st)
    print(allcounts,flush=True)
    result=dict(basis=D,small_matrices=2546776,unique_targets=len(by),restricted_survivors=sum(len(z) for z in by.values()),
                positive_controls=n,counts=dict(allcounts),seeds=detail,witnesses=witnesses)
    (ROOT/'search'/('lift64_swap.json' if swap else 'lift64.json')).write_text(json.dumps(result,indent=2))
def alternate_singular():
    mu=D[6];assert rank(orbit(mu))==12
    whole=tuple(sum(tr(mul(mu,mul(x,y)))<<k for k,y in enumerate(D)) for x in D)
    t,r,l,_=split(whole);assert rank(unpack(t))==6
    def norm(w):
        x=act(selector(orbit(w)),mu)
        q=(x&63)^(x>>6)
        k,i=min((((q>>i)|(q<<(6-i)))&63,i) for i in range(6))
        u=orbit(w)[i]
        f=act(selector(orbit(u)),mu)
        assert k==((f&63)^(f>>6))
        return k,u,f
    def phi(M,q):return action(M,q&21)^action(flip(M),q&42)
    f=subprocess.check_output([str(ROOT/'tmp/restrict64.exe'),'join'],input=f'{t}\n',text=True)
    roots=defaultdict(list)
    for ln in f.splitlines():
        q,a,b=map(int,ln.split())
        assert t==phi(a,q)^phi(b,7)
        assert rank(unpack(a))==rank(unpack(b))==2
        roots[q].append((a,b))
    log=(ROOT/'search/cover-swap.log').read_text().splitlines()
    full=[tuple(map(int,ln.split()[1:])) for ln in log if ln.startswith('singular ')]
    assert len(full)==526
    witnesses=[];allcounts=Counter();detail=[];cnt=Counter()
    tested=set()
    for x,y in full:
        q,u,g=norm(x);s,v,h=norm(y)
        assert q in (3,5,15,23) and s==7
        cnt[q]+=1
        st=Counter();checks=[]
        for a,b in roots[q]:
            if (g,h) not in tested:
                # Construct a positive test on both nontrivial support masks.
                A=complete(a,columns(a)[3],flip(columns(flip(a))[7]))
                B=complete(b,columns(b)[7],flip(columns(flip(b))[5]))
                test=tuple(i^j for i,j in zip(apply_full(A,g,True),apply_full(B,h,True)))
                tk,tright,tleft,_=split(test)
                assert tk==t and (A,B) in list(swap_trial(a,b,h,tright,flip(tleft),test,Counter(),g=g))
                tested.add((g,h))
            for A,B in swap_trial(a,b,h,r,flip(l),whole,st,checks,g):
                witnesses.append(dict(w0=u,w1=v,mu=mu,g=g,h=h,A=A,B=B))
        detail.append(dict(weights=[u,v],mu=mu,g=g,h=h,counts=dict(st),completions=checks))
        allcounts.update(st)
    print('non-normal',cnt,allcounts,'controls',len(tested),flush=True)
    result=dict(basis=D,small_matrices=2546776,mask_distribution=dict(cnt),roots={q:len(roots[q]) for q in cnt},
                positive_controls=len(tested),counts=dict(allcounts),seeds=detail,witnesses=witnesses)
    (ROOT/'search/lift64_singular.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':
    main(False);main(True);alternate_singular()
