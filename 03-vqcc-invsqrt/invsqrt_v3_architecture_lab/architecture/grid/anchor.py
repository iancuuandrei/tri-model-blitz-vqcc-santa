"""One physical anchor, then fifteen XOR updates on its unchanged low bits.
For a fixed prefix, one update reads only the other wires. There is NO
subtraction on the data path. All predicate evaluations are numerical.
"""
from joint_check import *
from peel import signed,encode,decode,toggle

def permute(src,dest):
    a=list(src)
    swaps=[]
    for i,x in enumerate(dest):
        y=a[i]
        if x==y:continue
        if x in a:a[a.index(x)]=y
        a[i]=x
        swaps.append(('SWAP',x,y))
    assert a==dest
    return swaps

def control(w,d,j,trace=False):
    # g'=g-t17-1=~r17. Compare to t_j-t17-1 to preserve the same
    # ordering as on g. t17 only needs the high code bit and d.
    p=((signed(w)>>(j+1))*2+1)<<(j+2)
    a=1-2*((w>>16)&1)
    t=mid.theta(p,d)-mid.theta(a<<17,d)-1
    mask=(1<<j)-1
    v=1^((t>>j)&1)^((w&mask)>(t&mask)).astype(np.int64)
    if trace:return v,t
    return v

def bound():
    x=np.arange(1,32769,dtype=np.int64)
    x[512:]=np.random.default_rng(42).integers(513,N+1,len(x)-512)
    k,q,d,g=normalized(x)
    h=encode(g,d)
    u=~(mid.theta(np.where(g<0,1<<17,-(1<<17)),d)-g)&32767
    common=[(np.ones_like(k),1),(q,7),(k,4),((k==9).astype(np.int64),1)]
    pre=common+[(u,15),((g>=0).astype(np.int64),1)]
    end=common+[(h,17)]
    rr=rank(pre);re=rank(end)
    ts=[];bs=[];ms=[];live=[];sg=[]
    w=u|((g>=0).astype(np.int64)<<16)|((u>>14)<<15)
    for j in range(14,-1,-1):
        bit,v=control(w,d,j,True)
        ts.append((v,j+1))
        ms.append(((v>>j)&1,1))
        sg.append((bit,1))
        live.append(rank(common+[(w,17),ts[-1]])-1)
        for b in range(1,j+1):
            m=(1<<b)-1;bs.append((((w&m)>(v&m)).astype(np.int64),1))
        w=w^(bit<<j)
    assert np.array_equal(signed(w),h)
    out={}
    for name,vs in [('toggle',sg),('threshold',ts),('borrow',bs+ms),('both',ts+bs)]:
        r=rank(pre+end+vs)
        out[name]=dict(rank=r,forward=r-rr,reverse=r-re,roundtrip=2*r-rr-re)
    return dict(witnesses=len(x),bounds=out,live_with_threshold=live,start=rr,final=re)

class Anchor(Bridge):
    def __init__(self,ext):
        super().__init__(ext,True)
        # G[0:15] plus a copy of the sign, followed by the direction of
        # the initial step. This is a fixed wire permutation at the cut.
        self.work=G+[28,self.flag]
        self.routing=permute(self.work,P[2:])
        assert self.flag==27
        self.prefix=[('X',w,None) for w in G]+[('CX',14,28,None)]
        self.digest=hashlib.sha256()
    def apply(self,sim,d,order):
        for j in order:
            w=sim.get_word(self.work)
            # Replace only the designated target bit. A different target
            # bit never changes its own control. This is the numerical gap.
            f=control(w,d,j)
            sim.q[self.work[j]]^=f.astype(bool)
    def forward(self,sim,d,g):
        sim.run(self.fw)
        assert not sim.q[self.spare].any()
        sim.run(self.prefix)
        self.apply(sim,d,range(14,-1,-1))
        h=sim.get_word(self.work,True)
        self.digest.update(h.astype('<i4').tobytes())
        return h
    def backward(self,sim,d,h):
        assert np.array_equal(sim.get_word(self.work,True),h)
        self.apply(sim,d,range(15))
        sim.run(self.prefix[::-1])
        assert not sim.q[self.spare].any()
        sim.run(self.rv)

class Direct:
    def __init__(self):
        self.work=G+[27,28]
        self.routing=permute(self.work,P[2:])
        self.prefix=[('X',28,None),('CX',14,28,None)]
        self.f=self.b=0
        self.digest=hashlib.sha256()
    def apply(self,sim,d,order):
        for j in order:
            w=sim.get_word(self.work)
            sim.q[self.work[j]]^=toggle(w,d,j).astype(bool)
    def forward(self,sim,d,g):
        sim.run(self.prefix)
        self.apply(sim,d,range(15,-1,-1))
        h=sim.get_word(self.work,True)
        self.digest.update(h.astype('<i4').tobytes())
        return h
    def backward(self,sim,d,h):
        assert np.array_equal(sim.get_word(self.work,True),h)
        self.apply(sim,d,range(16))
        sim.run(self.prefix[::-1])

def run_anchor(last=N,direct=False,controller=None):
    ext=exterior(2,2,True,True)
    bridge=controller if controller is not None else Direct() if direct else Anchor(ext)
    h=hashlib.sha256();z=hashlib.sha256()
    margin=2**63;ratio=0.
    for x in batches(last):
        ang,w=hybrid(x,ext,2,2,seed=42107+int(x[0]),bridge=bridge)
        t,tol=reference(x)
        err=abs((ang-t).view(np.int64))
        assert np.all(err<tol)
        slack=tol-err
        if slack.min()<margin:
            margin=int(slack.min());at=int(x[slack.argmin()])
        ratio=max(ratio,float((err/tol).max()))
        h.update(w.astype('<i8').tobytes());z.update(ang.astype('<u8').tobytes())
    if last==N:
        assert bridge.digest.hexdigest()==read(ROOT/'peel.json')['code_sha256']
        assert h.hexdigest()==read(ROOT/'mid.json')['observables_sha256']
        assert z.hexdigest()==read(ROOT/'check_mid.json')['phase_sha256']
    kind='16 numerical target toggles' if direct else 'one gate-level anchor + 15 numerical target toggles'
    if controller is not None:kind='16 Boolean truth tables, unevaluated in primitive gates'
    info=dict(inputs=last,grid=kind,swaps_per_direction=len(bridge.routing),
       other_blocks='gates',phase_failures=0,data_failures=0,measurement_transcripts_per_input=1,
       min_slack=margin,worst_x=at,max_ratio=ratio,phase_sha256=z.hexdigest(),observables_sha256=h.hexdigest(),
       code_sha256=bridge.digest.hexdigest(),first_forward=bridge.f,first_reverse=bridge.b,first=bridge.f+bridge.b,
       **ext[-1])
    info['remaining']=info['limit']-info['first']
    return info
if __name__=='__main__':
    bounds=bound();print(bounds,flush=True)
    save('anchor_cuts.json',bounds)
    for direct in (True,False):
        doc=run_anchor(direct=direct)
        print(doc,flush=True)
        save('direct.json' if direct else 'anchor.json',doc)
