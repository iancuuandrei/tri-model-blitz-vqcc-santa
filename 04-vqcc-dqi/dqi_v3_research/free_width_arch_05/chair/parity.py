# SPDX-License-Identifier: Apache-2.0
"""A gated projection with one original parity supplied on the port.
Cost the projection, not an unavailable simultaneous raw prefix."""
from local5 import *
from xwalk import inv_series
from pivot import xorprod,payprod,g
from chart import pack,equal,axpy,hold,vdm,powrow
MSET=(5,25,33)
def columns(src):
    blocks={m:np.zeros((len(src),m+5),np.uint16) for m in MSET}
    for pos,s in pieces(src,4096):
        ix=np.arange(s.shape[1])
        d=homogeneous(len(ix));q=d[:0];e=s
        for m in range(1,34):
            ok=e[0]!=0
            if not ok.any():break
            ix=ix[ok]
            d,q,e=ag.forward(d[:,ok],q[:,ok],e[:,ok],1)
            if m not in blocks:continue
            val=ag.solve(e,d,4)
            blocks[m][pos+ix]=np.vstack((I[d[:1]],d[1:],val)).T
    return blocks
def project_gate(sim,a,x,t,target):
    n=len(x);assert len(a)==n
    w0=sim.alloc(12);w1=sim.alloc(12)
    # Product of the two m-word vectors on the anti-diagonals m-1 and m.
    # Pad the first vector by an implicit zero, charged no wire.
    for pt,row in enumerate(vdm(n+1)):
        if not any(row[:n]):continue
        L,done=hold(sim,x,row[:n])
        # The field gate squares the entire weighted form. Precondition
        # the constants so the squared combination still uses p^j.
        R,undo=hold(sim,a,[M.sqrt(v) for v in powrow(pt,n)[::-1]])
        axpy(sim,w0,w1,pt)
        ag.times_square(sim,R,L,w0)
        axpy(sim,w0,w1,pt)
        undo();done()
    def pay(v,start):
        ids=sim.hmr(v)
        for k in range(start,n):ag.times_square(sim,a[k],x[n-1+start-k],ids,True)
        sim.settle(ids)
    ag.times_square(sim,t,w1,target[1])
    pay(w1,1)
    ag.times_square(sim,t,w0,target[0])
    # beta = a1² t^4. Form t^4 w0 in the now free word.
    p=sim.alloc(12);ops=ag.square_ops()
    sim.apply_linear(t,ops);ag.times_square(sim,t,w0,p)
    sim.apply_linear(t,ops[::-1]);ag.times_square(sim,a[0],p,target[1])
    ids=sim.hmr(p)
    sim.apply_linear(t,ops);ag.times_square(sim,t,w0,ids,True)
    sim.apply_linear(t,ops[::-1]);sim.settle(ids)
    pay(w0,0)
def trial(m,src,rows,p):
    N=len(src)
    active=rows[:,0]!=0
    controls=int.from_bytes(np.packbits(active,bitorder='little').tobytes(),'little')
    raw=src[:,p:2*m+p:2]
    initial=src[:,2*m+p:2*m+4:2]
    vals=rows[:,1:m+1].copy()
    # Test off-branch on nonzero occupied a, x and targets.
    vals[~active]=src[~active,:m]
    expected=initial.copy();expected[active]=rows[active,m+1+p:m+5:2]
    # The complete A, B and S do NOT fit. This replaces data positions
    # by the m requested old moment words. The missing map is not timed.
    state=np.hstack((vals,raw,initial))
    assert state.shape[1]<=71
    regs=[list(range(k*12,k*12+12)) for k in range(2*m+2)]
    t=list(range(853,865))
    payload=pack(state.T)+[0]*(852-12*len(regs))+[controls]+pack(rows[:,:1].T)
    sim=g.ExactGateSim(payload,N,24,865);before=sim.v.copy()
    def run():project_gate(sim,regs[:m],regs[m:2*m],t,regs[-2:]);sim.check_clean()
    run();fw=sim.t_count()
    assert sim.v[:24*m]==before[:24*m] and sim.v[24*m+24:]==before[24*m+24:]
    equal(sim,regs[-2:],expected.T)
    ops=sim.ops.copy();mid=sim.next_mid;phase=ag.phase_probe(sim,865);after=sim.ops.copy()
    run()
    r=ag.measurement(sim,before,phase,ops,mid,N,fw,fw,after)
    assert fw==42*(m+5) and sim.peak==889
    r.update(active=pop(active),bypass=pop(~active),parity=p,old_moments_granted=m,input_sha=sha(state),target_sha=sha(expected))
    print('VERIFIED',m,p,N,fw,r['peak_Q'],r['sign_lane_pairs'],flush=True)
    return r
def main():
    fast='--fast' in sys.argv
    raw=source()
    src=raw[99000:102400] if fast else np.vstack((raw,extras()))
    blocks=columns(src)
    tab={m:[trial(m,src,blocks[m],p) for p in (0,1)] for m in MSET}
    if fast:return
    stats=rec5('project35')['VERIFIED']['cohorts']
    for m,pair in tab.items():
        assert all(r['active']==sum(t['hits'][str(m)] for t in stats.values()) for r in pair)
    done5('parity',dict(cases=tab,all_signs=sum(r['sign_lane_pairs'] for pair in tab.values() for r in pair),
          scope='Separate parity ports. m old moment words granted in data slots. All phases and clean workspace counted for each such physical projection.'),
          dict(full_T=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
