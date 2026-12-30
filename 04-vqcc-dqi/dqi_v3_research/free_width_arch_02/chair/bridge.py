# SPDX-License-Identifier: Apache-2.0
"""A complete eight-word residual update across the 18->23->27 boundary,
on the supplied ordinary branch m=18,t=5,s=0. Other branches see identity.
No fresh copy of the previous E or any of the A coefficients. The five
borrowed D words are occupied and returned exactly even on disabled rows."""
from base import *
from exchange import group_head,encode,unpack
from opening import conditional_reciprocals,triangular_nonunit
from unit import mask,triangle,couple
from chart import pack,equal,hold,axpy,vdm,powrow
from pivot import g,xorprod,add
from hybrid import extract
def accumulate(sim,c,a,b,dst):
    # Add a*b mod z^len(dst), on the selected branch. The product is
    # never allocated. The interpolation column is the output direction.
    n=len(a)+len(b)-1
    assert len(dst)<=n
    mats=vdm(n)
    for pt in range(n):
        co=mats[pt][:len(dst)]
        if not any(co):continue
        L,release_L=hold(sim,a,powrow(pt,len(a)))
        R,release_R=hold(sim,b,powrow(pt,len(b)))
        j=next(j for j,k in enumerate(co) if k)
        def fan():
            for i,k in enumerate(co):
                if i!=j and k:axpy(sim,dst[j],dst[i],M.div(k,co[j]))
        fan()
        # dest[j] += co[j] * L * R. Use the linear map instead of extra wires.
        from chart import ops
        if co[j]!=1:sim.apply_linear(dst[j],ops(M.inv(co[j])))
        x,release_x=mask(sim,c,L)
        xorprod(sim,x,R,dst[j])
        release_x()
        if co[j]!=1:sim.apply_linear(dst[j],ops(co[j]))
        fan();release_R();release_L()
def program(sim,w,c,back):
    # 7+4+8+5+5+8=37 word ports out of 70. D are the seven nonconstant
    # coefficients in the division. U is initially the last four U words.
    D,U,K,X,Y,T=w[:7],w[7:11],w[11:19],w[19:24],w[24:29],w[29:]
    W=D[:5]
    assert len(T)==8
    costs=collections.Counter()
    def charge(label,f,*args):
        t=sim.t_count()
        f(*args)
        costs[label]+=sim.t_count()-t
    at=sim.t_count()
    r,ri,release=conditional_reciprocals(sim,c,X[0])
    def low(rev):
        def head():
            for src,dst in zip(X[1:],U):
                for i,j in zip(src,dst):sim.ccx(c,i,j)
        if not rev:head()
        triangular_nonunit(sim,c,X[1:],r,ri,U,rev)
        if rev:head()
    def high(rev):
        if not rev:triangle(sim,c,U,X+Y,False,5)
        triangular_nonunit(sim,c,X[1:],r,ri,Y,rev)
        if rev:triangle(sim,c,U,X+Y,True,5)
    def borrow():
        for j,k in zip(Y,W):add(sim,j,k)
    def a_side():
        # At this point Y holds J, U holds P[1:].
        if not back:charge('A_times_T',triangle,sim,c,U+Y,T,False)
        charge('high_JX',couple,sim,c,Y[1:],X,T[:4])
        if back:charge('A_times_T',triangle,sim,c,U+Y,T,True)
    def middle():
        # W = D[1:6] + J. On the other side of a second exchange
        # the same W*Y is added with W = D[1:6]. Their difference is J*Y.
        charge('borrowed_product',accumulate,sim,c,W,Y,T)
        charge('high_PY',couple,sim,c,U,Y,T[:4])
        charge('K_times_H',accumulate,sim,c,K,(X+Y)[:8],T)
    if back:charge('divide_D',triangle,sim,c,D,T,False)
    charge('low',low,False)
    if back:charge('borrowed_product',accumulate,sim,c,W,Y,T)
    charge('high',high,False)
    if not back:a_side()
    borrow()
    charge('high',high,True)
    middle()
    charge('high',high,False)
    borrow()
    if back:a_side()
    charge('high',high,True)
    if not back:charge('borrowed_product',accumulate,sim,c,W,Y,T)
    charge('low',low,True)
    if not back:charge('divide_D',triangle,sim,c,D,T,True)
    release();sim.check_clean()
    costs['scales']=sim.t_count()-at-sum(costs.values())
    return dict(costs)
def ports(d,wire,e):
    return np.vstack((d[1:8],wire[4:8],wire[8:16],e[:18]))
def choose(src):
    z=np.empty((37,len(src)),np.uint16)
    exp=np.empty_like(z)
    flag=np.zeros(len(src),np.uint16)
    for pos,s in pieces(src,4096):
        for ids,_,d,_,q,e in packets(s):
            m=len(q);J=pos+ids
            z[:,J]=np.vstack((e[:18],d[1:],q,e[18:]))[:37]
            exp[:,J]=z[:,J]
            if m!=18:continue
            state,levels=group_head(d,q,e[:10])
            live=(levels==23)&(e[0]!=0)
            if not live.any():continue
            ix=J[live]
            A,_,_=unpack(state[:,live],23)
            wire=encode(d[:,live],q[:,live],e[:10,live],A,0,5)
            a=ports(d[:,live],wire,e[:,live])
            z[:,ix]=a;exp[:,ix]=a;flag[ix]=1
            # Independent head-only traversal, using genuine (D,Q,E)
            # up to 18 residual words. Stop after the chosen five degrees.
            small=short_reference(d[:,live],q[:,live],e[:18,live])
            eq(small[:46],state[:,live])
            exp[-8:,ix]=small[46:]
    return z,exp,flag
def short_reference(d,q,e):
    from sweep import push
    s=blank(54,e.shape[1])
    s[:36:2]=d[1:];s[1:36:2]=q;s[36:]=e
    lev=np.full(e.shape[1],18,np.int32)
    for k in range(18,23):
        ids=np.flatnonzero(lev==k)
        if not len(ids):continue
        D,Q,E=unpack(s[:,ids],k)
        for a,u in groups(first(E[:23-k])):
            h=a+1;j=k+h
            assert j<=23
            A,B,T=push(D[:,u],Q[:,u],E[:,u],h)
            ix=ids[u]
            s[:2*j:2,ix]=A[1:];s[1:2*j:2,ix]=B;s[2*j:,ix]=T
            lev[ix]=j
    assert (lev==23).all()
    return s
def verify(src):
    z,exp,flag=choose(src)
    N=len(src);c=12*len(z)
    bit=int.from_bytes(np.packbits(flag,bitorder='little').tobytes(),'little')
    sim=g.ExactGateSim(pack(z)+[bit],N,48,841)
    regs=[list(range(12*i,12*(i+1))) for i in range(len(z))]
    prev=sim.v.copy()
    f=program(sim,regs,c,False)
    got=extract(sim.v[:c],N);eq(got,exp);assert sim.v[c]==bit
    ops=sim.ops.copy();mids=sim.next_mid
    phase=0
    for i in range(0,c+1,7):phase^=sim.v[i];sim.z_ext(i,sim.one)
    after=sim.ops.copy()
    b=program(sim,regs,c,True)
    assert sim.v==prev and sim.phase==phase and f==b
    assert sim.peak<=889 and sim.next_mid==2*mids and N*sim.next_mid==sim.hmr_checked_lanes
    assert sum(f.values())*2==sim.t_count()
    return dict(rows=N,active=pop(flag>0),disabled=pop(flag==0),ledger=f,peak_Q=sim.peak,
          forward_T=sum(f.values()),return_T=sum(b.values()),ops_forward=dict(ops),ops_return=dict(sim.ops-after),
          HMR_both=sim.next_mid,HMR_all=sim.hmr_checked_lanes,input_sha=fingerprint(z),output_sha=fingerprint(got),
          flag_sha=sha(flag),value_errors=0,phase_errors=0,dirty_scratch=0)
def main():
    src=source()
    table={};ref=read(ROUND/'receipts'/'opening.json')['VERIFIED']
    for name,x in [('designed',extras()),('historical',src[102400:]),('weighted',small(src[:102400]))]:
        row=verify(x);table[name]=row
        print('VERIFIED eight-word transport',name,row,flush=True)
        if '--fast' not in sys.argv:assert row['flag_sha']==ref['cohorts'][name]['flag_sha']
    if '--fast' in sys.argv:return
    write('bridge',dict(scope='m18,t5,s0, the first eight residual words in both senses. D1..D5 are dirty, restored. One branch bit supplied. The compressed input already exists. This includes, rather than adds to, the opening operation.',
        source_hash=sha(src),weighted=102400,historical=14,cohorts=table,
        HMR_checks=sum(v['HMR_all'] for v in table.values())),
        dict(encoding_T=None,controls_T=None,other_blocks_T=None,complete_Q=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
