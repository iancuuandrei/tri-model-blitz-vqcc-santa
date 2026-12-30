# SPDX-License-Identifier: Apache-2.0
"""Search a binary-linear family of sparse squarefree polynomials X^a + u(a)X+v(a)
for the neutral right child of a continued-fraction merge. a=0,1 use 1 and X."""
from core import *
from pivot import g,bitpack
from chart import pack
def coeffs(a,cols):
    u=v=0
    for i,(l,r) in enumerate(cols,1):
        if a>>i&1:u^=l;v^=r
    return u,v
def pad(a,cols):
    assert 0<=a<=35
    u,v=coeffs(a,cols)
    if a<2:
        assert not(u|v)
        return [0]*a+[1]
    return [v,u]+[0]*(a-2)+[1]
def residue(a,u,v,d):
    lo,hi=1,0
    for _ in range(a):lo,hi=M.mul(d,hi),lo^hi
    return lo^v,hi^u
def valid_places(a,u,v):
    return all(residue(a,u,v,int(d))!=(0,0) for d in places())
def find():
    x=np.arange(4096,dtype=np.int32)
    xp=[np.ones(4096,np.int32)]
    for _ in range(35):xp.append(mul(xp[-1],x))
    def candidates(t,cols):
        cases=[(a,*coeffs(a,cols)) for a in range(t,min(2*t,36))]
        for new in range(1,4096):
            if any(old==new for _,old,_ in cases):continue
            allowed=np.arange(4096,dtype=np.int32)
            for a,old,v in cases:
                forbidden=xp[a]^mul(x,new^old)^v
                bad=np.zeros(4096,dtype=bool);bad[forbidden]=True
                allowed=allowed[~bad[allowed]]
                if not len(allowed):break
            for c in allowed:
                if all(valid_places(a,old^new,v^int(c)) for a,old,v in cases):
                    yield new,int(c)
    base=[]
    for t in (2,4):base.append(next(candidates(t,base)))
    for i,c8 in enumerate(candidates(8,base)):
        if i>=32:break
        prefix=base+[c8]
        c16=next(candidates(16,prefix),None)
        print('SEARCH',i,c8,c16,flush=True)
        if c16 is None:continue
        prefix.append(c16)
        c32=next(candidates(32,prefix),None)
        if c32 is not None:return tuple(prefix+[c32])
    raise ValueError('search exhausted for prefix')
def verify(cols):
    x=np.arange(4096,dtype=np.int32)
    ps=[]
    for a in range(36):
        f=pad(a,cols);u,v=coeffs(a,cols)
        assert len(f)==a+1 and f[-1]==1 and valid_places(a,u,v)
        z=np.zeros_like(x)
        for c in reversed(f):z=mul(z,x)^c
        assert not (z[1:]==0).any() and bool(z[0]==0)==(a==1)
        if a>=2:
            assert u and v
            if a&1:assert f[0]==v  # F + X F' = v, a nonzero constant
            else:assert f[1]==u    # F' = u
        ps.append(f)
    return ps
def load(sim,cols):
    # The five previously computed degree bits survive the seed injection.
    # Columns map bits of floor(a/2) to the two lowest field elements.
    for i,(u,v) in enumerate(cols):
        for bit in g.bits(v):sim.cx(840+i,bit)
        for bit in g.bits(u):sim.cx(840+i,12+bit)
def trial(val,cols,ps):
    w=len(val)
    rnd=np.random.default_rng(763508)
    z=rnd.integers(0,4096,size=(70,w),dtype=np.uint16)
    dest=z.copy()
    for a0 in np.unique(val):
        a=int(a0);ids=val==a
        z[:a,ids]=0
        if a<35:z[a,ids]=dest[a,ids]=1
        dest[:a,ids]=np.array(ps[a][:-1],np.uint16)[:,None]
        z[35:35+a,ids]=dest[35:35+a,ids]=0
    q=bitpack(val>>1)[:5]
    start=pack(z)+q
    sim=g.ExactGateSim(start,w,0,845)
    load(sim,cols)
    assert sim.v==pack(dest)+q
    ops=sim.ops.copy();phase=0
    for bit in range(24):phase^=sim.v[bit];sim.z_ext(bit,sim.one)
    after=sim.ops.copy()
    load(sim,cols)
    sim.check_clean()
    assert sim.ops-after==ops and sim.v==start and sim.phase==phase
    assert sim.next_mid==sim.t_count()==0 and sim.peak==845
    return dict(rows=w,deficit_histogram=np.bincount(val,minlength=36).tolist(),
        T_both=0,HMR=0,ops_each=dict(ops),peak_Q=sim.peak,
        dirty_scratch=0,value_errors=0,phase_errors=0)
def main():
    cols=find()
    ps=verify(cols)
    assert cols==((1,2055),(6,20),(13,3107),(577,771),(2,45))
    ref=read(ROOT/'receipts'/'bridge.json')['VERIFIED']
    from lifting import rational
    from direct import special
    def deficits(src):
        out=[]
        for i in range(0,len(src),4096):
            _,d=rational(src[i:i+4096].T.astype(np.int32),35)
            out.append(np.argmax(d[::-1]!=0,axis=0))
        return np.concatenate(out)
    src=np.load(ROOT/'tmp'/'S.npy',allow_pickle=False,mmap_mode='r')
    assert sha(src)==ref['source_hash']
    special0=np.column_stack([s for _,_,s in special()]+[np.zeros((70,1),np.int32)]).T.astype(np.uint16)
    local=trial(deficits(src),cols,ps)
    directed=trial(deficits(special0),cols,ps)
    for row,name in ((local,'local'),(directed,'directed')):
        assert row['deficit_histogram']==ref[name]['deficits']
    assert local['ops_each']==directed['ops_each']
    print('VERIFIED seed',cols,local['ops_each'],local['rows'],directed['rows'])
    store('seed',dict(VERIFIED=dict(
        scope='Inject the neutral tail only. The five live control bits are floor(deficit/2). No cost credit for making, routing or clearing these controls.',
        weighted=102400,historical=14,source_hash=sha(src),columns=cols,family=ps,
        field_cases=36*4096,place_checks=36*len(places()),local=local,directed=directed),
        PROJECTED=dict(front_T=None,degree_control_T=None,degree_cleanup_T=None,new_score=None,net_saving=None,build=False)))
if __name__=='__main__':main()
