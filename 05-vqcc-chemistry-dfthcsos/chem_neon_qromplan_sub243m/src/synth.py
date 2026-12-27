# SPDX-License-Identifier: Apache-2.0
"""Build a cache of address functions, fit mixed planes and emit source plans."""
from group import *

A=1219
ALL=(1<<A)-1
AH=(1<<76)-1
AL=(1<<15)-1
CODED=[2,3,4,6,8,9,10,12,13,14]
def pack(a):return int.from_bytes(np.packbits(a,bitorder='little').tobytes(),'little')
def wordcols(d):
    return [pack((d[:,j]>>t)&1) for j in range(5) for t in range(7)]
def deadmask(w,tree):
    live=np.zeros((A,76),bool);live[:,0]=1
    out=np.zeros_like(w,bool)
    for i,(a,b) in enumerate(tree):
        out[:,i]=~live[:,a]
        live[:,b]=live[:,a] & (w[:,i]%64!=0)
        live[:,a]&=w[:,i]%64!=32
    return out

class Cache:
    def __init__(self):
        self.lines=['plan 1','sel 11','words 5 7','scratch 80']
        self.cache={}
        self.values={i:pack((np.arange(A)>>i)&1) for i in range(11)}
        self.S={};add(self.S,ALL,1<<128)
        for i,v in self.values.items():add(self.S,v,1<<i)
        for start,width in [(0,4),(4,7)]:
            for m in sorted(range(1,1<<width),key=int.bit_count):
                if (m<<start)>=A:continue
                ids=[start+i for i in bits(m)]
                if len(ids)==1:
                    self.cache[m<<start]=ids[0]
                    continue
                a=self.cache[(m&(m-1))<<start];b=ids[0]
                f=self.values[a]&self.values[b]
                if solve(self.S,f) is not None:continue
                t=46+len(self.values)-11
                self.cache[m<<start]=t;self.values[t]=f
                add(self.S,f,1<<t)
                self.lines.append(f's {t} = {a} * {b}')
        assert len(self.values)==91
        self.L=[solve(self.S,pack(np.arange(A)%16==i)) for i in range(1,16)]
        self.H=[solve(self.S,pack(np.arange(A)//16==i)) for i in range(1,77)]
    def val(self,form):
        return reduce(xor,(self.values[i] if i!=128 else ALL for i in bits(form)),0)
    def compile(self,targets,pool,path):
        lines=self.lines.copy(); residual=targets.copy()
        for y,z,h,g,fan in pool:
            a=mul(y,self.L)^mul(g,self.H)
            b=mul(z,self.L)^mul(h,self.H)
            if not (a and b and fan):continue
            f=self.val(a)&self.val(b)
            if a==b:raise RuntimeError('dependent controls')
            if not (a&~b):a,b=b,a
            u=next(bits(a&~b));v=next(bits(b))
            assert u!=128 and v!=128
            def form(t,m):
                return ' '.join(map(str,[t,*bits(m^(1<<t))]))
            idx=list(bits(fan));q=[11+i for i in idx]
            lines.append(f's {q[0]} = {form(u,a)} * {form(v,b)}'+(' > '+' '.join(map(str,q[1:])) if len(q)>1 else ''))
            for i in idx:residual[i]^=f
        for i,f in enumerate(residual):
            m=solve(self.S,f)
            assert m is not None,(i,'uncovered residual')
            if not m:continue
            lines.append(f'l {11+i}'+(' ~' if m>>128 else '')+' = '+' '.join(map(str,bits(m&((1<<128)-1)))))
        lines.extend(f'e {i}' for i in range(34+len(self.values),45,-1))
        path.write_text('\n'.join(lines)+'\n')
        return sum(x.startswith('s ') for x in lines)

def basis(cache,targets):
    S=cache.S.copy();out=[];reach=[]
    for j,f in enumerate(targets):
        v=solve(S,f)
        if v is None:
            add(S,f,1<<(129+len(out)))
            out.append(j);reach.append(1<<j)
        else:
            for i in bits(v>>129):reach[i]^=1<<j
    return out,reach
def mixed(f):
    m=[]
    for i in range(1,77):
        x=((f>>(16*i))^f)&65535
        m.append((x>>1)^((x&1)*AL))
    return m
def cell(a):
    # A toggle has a rank-one mixed part. The first bank and first
    # low address are the reference, so they affect the other indices.
    h,l=divmod(a,16)
    return (1<<(l-1) if l else AL,0,1<<(h-1) if h else AH,0,0)
def rows_from(t):
    y,z,h,g,_=t
    return [((h>>i&1)*y)^((g>>i&1)*z) for i in range(76)]
def hcol(X):
    return [sum((x>>j&1)<<i for i,x in enumerate(X)) for j in range(15)]
def syndrome(t,vs,zs):
    y,z,h,g,_=t
    a=0
    for v in vs:
        a=(a<<76)^((y&v).bit_count()%2*h)^((z&v).bit_count()%2*g)
    for w in zs:
        a=(a<<15)^((h&w).bit_count()%2*y)^((g&w).bit_count()%2*z)
    return a
def eliminate(X,pool,free,vs,zs,rng):
    # Combine previous products and permitted point toggles. All constraints
    # on a block are solved jointly for each individual selected output.
    C=[syndrome(t,vs,zs) for t in pool]
    S=span(C);result=[];maps={}
    for x,holes in zip(X,free):
        key=tuple(holes)
        if key not in maps:
            T=S.copy()
            for a in holes:add(T,syndrome(cell(a),vs,zs),1<<(len(pool)+a))
            maps[key]=T
        rhs=0
        for v in vs:rhs=(rhs<<76)^mul(v,hcol(x))
        for w in zs:rhs=(rhs<<15)^mul(w,x)
        v=solve(maps[key],rhs)
        if v is None:return
        result.append(v)
    # Row projection. Represent the kernel of low directions explicitly.
    B=perp(vs,15)
    n=len(B);R=span(B)
    rows=[0]*76
    for j,(x,fold) in enumerate(zip(X,result)):
        val=x.copy()
        for k in bits(fold):
            t=pool[k] if k<len(pool) else cell(k-len(pool))
            y,z,h,g,_=t
            for i in bits(h):val[i]^=y
            for i in bits(g):val[i]^=z
        for i,r in enumerate(val):
            p=solve(R,r)
            assert p is not None
            rows[i]|=p<<(n*j)
    return rows,B,result

def choose_cover(rows,B,b,rng,tries=3):
    n=len(B); N=n*b
    F=perp(rows,N);rank=N-len(F)
    lim=min(len(F),n-2) if b>=6 else min(len(F),max(0,n-4))
    if (N-lim)%2 and lim and b>=6:lim-=1
    def trial(phi):
        if space(phi,n,b)<((N-len(phi))&~1):return
        raw=expand(rows,phi,n,b,rng)
        if raw is not None:return [(mul(y,B),mul(z,B),h,g,s) for s,y,z,h,g in raw]
    if b==6 and len(F)==n and (N-n+1)%2==0:
        for phi in good_extension(F,n,b,rng):
            v=trial(phi)
            if v:return v
    for size in range(lim,-1,-1):
        if size and (N-size)%2:continue
        for i in range(1 if size==len(F) else tries):
            if size==len(F):phi=F
            else:
                phi=[];S={}
                while len(phi)<size:
                    x=mul(rng.getrandbits(len(F)),F)
                    if add(S,x,1) is None:phi.append(x)
            v=trial(phi)
            if v:return v
    raise RuntimeError('no cover')

def first(X,rng,attempts=25):
    # Only the first two non-reference low points are present in bank 76.
    # Extend the 75 complete rows by a syndrome selected for high parity.
    rows=[sum(x[i]<<(15*j) for j,x in enumerate(X)) for i in range(76)]
    null=perp(rows[:75],90)
    if len(null)!=15:return
    free=[j for j in range(90) if j%15>=2]
    for phi in good_extension(null,15,6,rng,attempts):
        def syn(x):return sum(((x&v).bit_count()%2)<<j for j,v in enumerate(phi))
        S=span([syn(1<<i) for i in free])
        a=solve(S,syn(rows[-1]))
        if a is None:continue
        row=rows[-1]^sum(1<<free[i] for i in bits(a))
        raw=expand(rows[:75]+[row],phi,15,6,rng)
        if raw:return [(y,z,h,g,s) for s,y,z,h,g in raw]

def block(X,pool,free,rng,b,effort):
    # Prefer removing a full low coordinate. A row is worth trying
    # when the number of remaining coordinates allows another pair to go.
    if not pool:
        v=first(X,rng) if b==6 else None
        if v:return v,[0]*b,dict(cols=0,rows=0,extension=True)
    best=None
    def attempt(vs,zs):
        nonlocal best
        p=eliminate(X,pool,free,vs,zs,rng)
        if p is None:return False
        rows,B,fold=p
        if best and (len(span(rows))+1)//2>=len(best[0]):return True
        terms=choose_cover(rows,B,b,rng)
        if best is None or len(terms)<len(best[0]):
            best=terms,fold,dict(cols=len(vs),rows=len(zs),rank=len(span(rows)))
        return True
    if len(pool)>=100 and b<=5:
        for _ in range(effort*2):
            # Two random nonzero labels, every low point touched by one.
            m=[rng.randint(1,3) for i in range(15)]
            vs=[sum(((x>>j)&1)<<i for i,x in enumerate(m)) for j in (0,1)]
            if attempt(vs,[]):break
    if pool:
        for k in range(effort):
            v=AL if not k else AL^rng.getrandbits(15)&rng.getrandbits(15)&rng.getrandbits(15)
            if b==6:
                if attempt([v],[rng.getrandbits(76) for _ in range(4)]):break
                if k+1>=effort//2 and attempt([v],[rng.getrandbits(76) for _ in range(2)]):break
            elif best is None and attempt([v],[]):break
    if best is None or len(best[0])>38:
        v=first(X,rng) if b==6 else None
        if v:best=v,[0]*b,dict(cols=0,rows=0,extension=True)
        else:attempt([],[])
    return best

def synth(cache,w,dead,k,path,rng,effort=8,seed=None):
    prev=w[:,k*5-5:k*5] if k else 0
    targets=wordcols(w[:,k*5:k*5+5]^prev)
    out,reach=basis(cache,targets)
    r=len(out)
    holes=[]
    for fan in reach:
        free=np.ones(A,bool)
        for i in bits(fan):
            if i%7<2:free[:]=False
            free&=dead[:,k*5+i//7]
        holes.append(list(map(int,np.flatnonzero(free)))+list(range(A,1232)))
    idx=list(range(r));rng.shuffle(idx)
    # Give the late blocks more address freedom. The first has no pool,
    # and is selected over shuffled output bases and all row extensions.
    idx.sort(key=lambda i:len(holes[i]))
    if seed:
        idx[:12]=rng.sample(idx[:12],12)
    idx=idx[:6]+sorted(idx[6:],key=lambda i:(len(holes[i]),out[i]//7))
    pool=[];groups=[]
    for j in range(0,r,6):
        sl=idx[j:j+6]; b=len(sl)
        X=[mixed(targets[out[i]]) for i in sl]
        free=[holes[i] for i in sl]
        terms,maps,desc=block(X,pool,free,rng,b,effort)
        F=[reach[i] for i in sl]
        for h,mask in enumerate(maps):
            for m in bits(mask):
                if m<len(pool):
                    *head,s=pool[m]
                    pool[m]=(*head,s^F[h])
                elif m-len(pool)<A:
                    for q in bits(F[h]):targets[q]^=1<<(m-len(pool))
        for y,z,h,g,s in terms:pool.append((y,z,h,g,mul(s,F)))
        groups.append(dict(**desc,products=len(terms),outputs=[out[i] for i in sl],
                           free_cells=[len(v)-13 for v in free],refans=sum((m&((1<<(len(pool)-len(terms)))-1)).bit_count() for m in maps)))
    written=np.zeros((A,5),np.int64)
    for i,t in enumerate(targets):written[:,i//7]|=np.unpackbits(np.frombuffer(t.to_bytes((A+7)//8,'little'),np.uint8),bitorder='little')[:A].astype(np.int64)<<(i%7)
    written^=prev
    changes=written!=w[:,5*k:5*k+5]
    assert not np.any(changes&~dead[:,5*k:5*k+5])
    cost=cache.compile(targets,pool,path)
    return dict(k=k,ccx=cost,groups=groups,rank=r,dead_changed=int(changes.sum())),written

def run(folder,tries,effort,seed):
    dest=Path(folder);dest.mkdir(exist_ok=True)
    d=dict(np.load('guarded.npz'))
    w=d['angle_words'].copy()
    dm=deadmask(w,d['tree_edges'])
    cache=Cache()
    start=time.time();report=[]
    for k in CODED:
        # Keep all five uncoded loaders unchanged at the entry to their runs.
        dead=dm.copy()
        if k+1 not in CODED and k!=14:dead[:,5*k:5*k+5]=False
        best=None
        for trial in range(tries):
            rng=Random(seed+10000*k+trial)
            tmp=dest/'trial.plan'
            row,changed=synth(cache,w,dead,k,tmp,rng,effort,trial)
            if best is None or row['ccx']<best['ccx']:
                best=row;bestw=changed
                (dest/f'angle_k_{k}.plan').write_bytes(tmp.read_bytes())
                print(k,trial,row['ccx'],[g['products'] for g in row['groups']],row['dead_changed'],round(time.time()-start,2),flush=True)
                best.update(trial=trial,seed=seed,effort=effort)
        w[:,5*k:5*k+5]=bestw
        report.append(best)
        d['angle_words']=w
        np.savez(dest/'factor.npz',**d)
        (dest/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print('coded',sum(r['ccx'] for r in report),flush=True)
if __name__=='__main__':run(sys.argv[1],*map(int,sys.argv[2:]))
