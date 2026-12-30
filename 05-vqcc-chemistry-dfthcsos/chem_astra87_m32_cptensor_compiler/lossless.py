# SPDX-License-Identifier: Apache-2.0
"""Exact transition tables from two cold releases, no reference compiler imports."""
from proof_lab import *
import zipfile,io,itertools,gc
ROOT=Path.cwd().parent
def read_array(z,name):
    x=io.BytesIO(z.read(name+'.npy'))
    assert x.read(8)==b'\x93NUMPY\x01\x00'
    h=ast.literal_eval(x.read(int.from_bytes(x.read(2),'little')).decode('latin1'))
    if h['fortran_order']:raise ValueError(h)
    data=x.read()
    w=int(h['descr'][-1])
    if w!=1:data=bytes(int.from_bytes(data[i:i+w],'little') for i in range(0,len(data),w))
    return data
def archive(case):
    d=ROOT/('chem_neon77_hybrid_38_47_allgreen' if case==77 else 'chem_astra86_certify_f10_274m_allgreen')
    path=d/'release/submission.npz'
    with zipfile.ZipFile(path) as z:
        data=read_array(z,'angle_words')
    sig=hashlib.sha256(data).hexdigest()
    assert sig==('d4834f344cfd47570690a5c6682384cf194940a2f76fdc7344a4eb511c533a31' if case==77 else 'a0fc1726047db5366204dde1733497146a7bc68922b3d85c1727bbc4964513ac'),sig
    return data,dict(filename=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),angle_sha256=sig)
def basis(values):
    s=Space();v=[]
    for x in values:
        if s.add(x,1<<len(v)):v.append(x)
    return s,v
def axes(delta,M,shear=()):
    H=(len(delta)+M-1)//M
    r=[[None]*M for _ in range(H)]
    for a,d in enumerate(delta):r[a//M][apply_gates(a,shear) if M==32 else a%M]=d
    lo=[x^r[0][0] for x in r[0]]
    first=[next(i for i,d in enumerate(row) if d is not None) for row in r]
    hi=[row[i]^lo[i] for i,row in zip(first,r)]
    mix=[[0 if d is None else d^hi[h]^lo[l] for l,d in enumerate(row)] for h,row in enumerate(r)]
    return hi,lo,mix
def factor(delta,shear):
    hi,lo,mix=axes(delta,32,shear)
    output,fan=basis(itertools.chain.from_iterable(mix))
    mat=[[output.solve(x) for x in row] for row in mix]
    high_rank=len(basis([sum(x<<(35*i) for i,x in enumerate(row)) for row in mat])[0])
    low_rank=len(basis([sum(x<<(35*i) for i,x in enumerate(col)) for col in zip(*mat)])[0])
    atoms=[]
    for j,c in enumerate(fan):
        rows=[sum(((x>>j)&1)<<i for i,x in enumerate(row)) for row in mat]
        space,v=basis(rows)
        us=columns([space.solve(r) for r in rows],len(v))
        atoms.extend((u,g,word(c)) for u,g in zip(us,v))
    bylow=[]
    for l,row in enumerate(zip(*mix)):
        s,v=basis(row)
        f=columns([s.solve(x) for x in row],len(v))
        bylow.extend((x,1<<l,word(y)) for x,y in zip(f,v))
    a=min((atoms,bylow),key=len)
    u,v,w=zip(*a)
    plan=dict(s=128,L=31,gates=shear,hi=list(map(word,hi)),lo=list(map(word,lo)),u=u,v=v,w=w)
    return plan,dict(upper=len(a),by_output=len(atoms),by_low=len(bylow),unfoldings=[high_rank,low_rank,len(output)],lower=max(high_rank,low_rank,len(output)),shear=shear)
def exact32(x,y):
    delta=[a^b for a,b in zip(x,y)]
    rng=random.Random(8787)
    tries=[[]]+[[(rng.randrange(5,11),j) for j in range(5)] for _ in range(7)]
    records=[];best=None
    for gates in tries:
        plan,rec=factor(delta,gates);records.append(rec)
        if best is None or rec['upper']<len(best['u']):best=plan
    proof=prove(compile_cp(x,y,best),x,y)
    assert proof['ccx']==66+len(best['u'])
    paired=prove(compact_cp(x,y,best),x,y)
    return dict(search=records,rank_upper=len(best['u']),paired=paired,**proof)
class CompleteBanks:
    """Hold only 92 full banks, then extend once after closing all low terms."""
    def __init__(self,x,y,convert):
        self.b=b=Builder(len(x),16,x,y,False)
        b.free_sign=True
        b.expose=[(11+i-1,11+i) for i in gauge_indices()]
        for a,t in b.expose:b.emit('CX',a,t)
        sign=[t for _,t in b.expose];b.protected=set(sign)
        self.live={ONE:(1<<93)-1,**dict(b.hvals)}
        self.rows=(1<<92)-1
        self.high=Space()
        for q,z in self.live.items():self.high.add(z&self.rows,1<<q)
        self.stack=[];self.convert=convert
        self.gauges=[]
        self.hi0=Space()
        self.hi0.add((1<<46)-1,1<<ONE)
        mono={1<<i:5+i for i in range(6)}
        for m in range(1,46):
            if m not in mono:
                bit=m&-m
                mono[m]=self.andbit(mono[m^bit],mono[bit])
            assert self.hi0.add(table(46,m),1<<mono[m])
        self.mono=mono
        checks=bitcheck(len(x),8,x,y,[3<<(j-1) for j in gauge_indices()])
        for q,zz in zip(sign,checks):
            p=sum(((zz>>(2*h))&1)<<h for h in range(93))
            deriv=sum((((zz>>(2*h))^(zz>>(2*h+1)))&1)<<h for h in range(92))
            if convert:
                z0=sum(((deriv>>(2*h))&1)<<h for h in range(46))
                z1=sum(((deriv>>(2*h+1))&1)<<h for h in range(46))
                u=self.hi0.solve(z0);v=self.hi0.solve(z0^z1)
                # h0 times an arbitrary linear form on the upper six bits.
                tmp=self.linear_product(v,u)
                self.gauges.append((tmp,q))
                b.emit('CCX',3,tmp,q)
            else:assert not deriv
            self.live[q]=p
            assert self.high.add(p&self.rows,1<<q)
        # All remaining directions are products of h0 and upper monomials.
        for m,q in list(mono.items()):
            v=self.live[q]&self.live[4]
            if self.high.reduce(v&self.rows)[0]:self.andbit(4,q)
        assert len(self.high)==92 and len(b.occupied)==79
        b.high=self.high
    def eval(self,mask):
        v=0
        for q in ones(mask):v^=self.live[q]
        return v
    def andbit(self,u,v):
        b=self.b;q=b.take()
        b.emit('CCX',u,v,q);self.stack.append((q,u,v))
        self.live[q]=self.live[u]&self.live[v]
        assert self.high.add(self.live[q]&self.rows,1<<q)
        return q
    def linear_product(self,v,u):
        b=self.b;r=b.take();tmp=b.take()
        b.linear(v,tmp);b.emit('CCX',4,tmp,r);b.linear(v,tmp);b.free(tmp)
        b.linear(u,r)
        self.stack.append((r,4,v,u))
        self.live[r]=self.eval(u)^(self.live[4]&self.eval(v))
        assert self.high.add(self.live[r]&self.rows,1<<r)
        return r
    def finish(self,high):
        b=self.b
        assert not b.lstack
        # The last rank is needed only for a high correction at a=1472.
        u,v=self.mono[2],self.mono[44]
        tail=b.take();b.emit('CCX',u,v,tail)
        self.live[tail]=self.live[u]&self.live[v]
        full=Space()
        for q,x in self.live.items():full.add(x,1<<q)
        assert len(full)==93
        for j,r in enumerate(high):
            if r:b.fan(full.solve(r),1<<j)
        b.erase(tail,u,v)
        for z,g in reversed(self.gauges):b.emit('CCX',3,z,g)
        for item in reversed(self.stack):
            if len(item)==3:b.erase(*item)
            else:
                r,h,c,u=item;b.linear(u,r)
                t=b.take();b.linear(c,t);b.erase(r,h,t);b.linear(c,t);b.free(t)
        return b.finish()
def exact16(x,y,convert):
    mask=packed([63]*5)
    delta=[(i^j)&mask for i,j in zip(x,y)]
    hi,lo,mix=axes(delta,16)
    for row in [lo]+mix:
        for i in (1,2,4,8):
            for l in range(16):
                if i&l:row[l]^=row[i^l]
    span,fan=basis(itertools.chain.from_iterable(mix))
    coeff=[columns([span.solve(x) for x in col[:92]],len(fan)) for col in zip(*mix)]
    banks=CompleteBanks(x,y,convert)
    b=banks.b
    high=columns(hi,35)
    schedule=[(1,7),(2,11),(4,13),(8,14),(3,12),(5,6),(9,10),(15,0)]
    work={}
    for i,j in schedule:
        group=[]
        for f,g,t in zip(coeff[i],coeff[j],fan):
            if not (f or g):continue
            if j:
                lo[i|j]^=t
                cross=banks.eval(b.high.solve(f))&banks.eval(b.high.solve(g))
                for bit in ones(t):high[bit]^=cross
            group.append((f,g,t))
        work[i]=group
    def push(m,child):
        u=b.low[child];v=b.low[m^child];t=b.take()
        b.emit('CCX',u,v,t);b.low[m]=t
        b.lstack.append((m,t,u,v))
    def pop(m):
        k=next(i for i,r in enumerate(b.lstack) if r[0]==m)
        _,q,u,v=b.lstack.pop(k);del b.low[m];b.erase(q,u,v)
    def write(i,j):
        for f,g,t in work[i]:b.paired(i,j,f,g,t)
    def adjust(m):b.fan(1<<b.low[m],lo[m])
    for m in (1,2,4,8):adjust(m)
    push(3,1);adjust(3)
    for i,j in [(1,7),(2,11)]:
        push(j,3);adjust(j);write(i,j);pop(j)
    push(12,4);adjust(12);write(3,12)
    push(15,3);adjust(15)
    for f,_,t in work[15]:
        target,*rest=b.targets(t)
        z=b.high.solve(f)
        pivot=next(ones(z&((1<<128)-1)))
        arg=z^(1<<pivot)
        for q in rest:b.emit('CX',target,q)
        b.linear(arg,pivot);b.emit('CCX',pivot,b.low[15],target);b.linear(arg,pivot)
        for q in rest:b.emit('CX',target,q)
    pop(15);pop(3)
    for i,j in [(4,13),(8,14)]:
        push(j,12);adjust(j);write(i,j);pop(j)
    pop(12)
    for i,j in [(5,6),(9,10)]:
        push(i,1);push(j,2);adjust(i);adjust(j);write(i,j);pop(i);pop(j)
    ops=banks.finish(high)
    proof=prove(ops,x,y)
    writes=sum(map(len,work.values()))
    assert proof['ccx']==80+10*convert+11+writes
    return dict(m=len(fan),writes=writes,high=80+10*convert,low=11,cp_terms=sum(bool(x) for row in coeff for x in row),**proof)
def main():
    out=[]
    for case in (77,86):
        data,info=archive(case)
        for k in ([14] if case==77 else [4,5,6,7,8,10,11,12,13,14]):
            x=[packed(data[a+5*k-5:a+5*k]) for a in range(0,len(data),75)]
            y=[packed(data[a+5*k:a+5*k+5]) for a in range(0,len(data),75)]
            m16=exact16(x,y,case==86)
            m32=exact32(x,y)
            out.append(dict(case=case,input=info,k=k,M16=m16,M32=m32,benchmark=244 if case==77 else 262))
            print(case,k,m16['ccx'],m32['ccx'],peak(),flush=True)
            save('lossless.json',dict(tables=out,peak_bytes=peak(),pid=os.getpid()))
            gc.collect()
if __name__=='__main__':main()

