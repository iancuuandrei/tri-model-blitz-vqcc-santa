# SPDX-License-Identifier: Apache-2.0
"""Stress the branch using the inverse 3x3 polynomial map to generate
inputs. The oracle never divides by b mod Q or c mod Q. Earlier carried
head values are arbitrary and the two spectator words are dirty."""
from last import *
import inspect
def fixture(n,delta):
    rng=np.random.default_rng(763029)
    def rand(k):return rng.integers(0,4096,(k,n),dtype=np.int32)
    def nz():return rng.integers(1,4096,n,dtype=np.int32)
    x=rand(71);y=x.copy();beta=nz()
    groups=np.arange(n)%4
    a=x[:4];b=x[4:7]
    b[:]=0
    singleton=(groups==1);linear_b=(groups==2);quad_b=groups==3;special=groups==0
    b[0]=beta
    b[1,linear_b]=nz()[linear_b]
    b[2,quad_b]=nz()[quad_b];b[1,quad_b]=b[2,quad_b]^nz()[quad_b]
    h=rand(3);h[2]=nz()
    lin=A.prod_vec(b,h);lin[0]^=1
    a[:,linear_b]=lin[:4,linear_b];a[3,singleton]=nz()[singleton]
    q=A.prod_vec(b,rand(2));q[0]^=1;a[:,quad_b]=q[:,quad_b]
    b[0,special]=mul(beta[special],delta);b[1,special]=b[2,special]=beta[special]
    rem=A.poly_mod_quad_vec(a,delta)
    a[0,special&~rem.any(axis=0)]^=1
    eq(~A.poly_mod_quad_vec(b,delta).any(axis=0),special)
    assert a[:,special].any(axis=0).all()
    y[:7]=x[:7]
    for j in (0,1):
        off=7+3*j
        T=rand(2);tau=rand(1)[0]
        u=A.poly_mod_quad_vec(A.prod_vec(a,T),delta)
        p=A.poly_mod_quad_vec(A.prod_vec(b,T),delta)
        t=A.prod_vec(a,p)
        t[:4]^=A.prod_vec(b,u)
        rem0,part=A.divmod2(t,delta);assert not rem0.any()
        x[off:off+3]=part^mul(tau,b)
        y[off:off+2]=T
        sig=p[1].copy()
        assert not sig[special].any()
        for i in reversed(range(7)):
            start=13+i*8;head=start+4+2*j
            z=y[head:head+2]
            z^=mul(tau,x[start+2:start+4]);sig^=z[1]
            tau^=mul(sig,x[start+1])
        y[off+2]=tau
    return x.astype(np.uint16),y.astype(np.uint16)
def main():
    q='--fast' in sys.argv
    d,op=ready();delta=d.D[-1];n=128 if q else 102400
    last=inspect.getclosurevars(op.__globals__['recurse']).nonlocals['last']
    x,y=fixture(n,delta);s=g.ExactGateSim(pack(x),n,25,852);s.books={}
    before=s.v.copy();w=[list(range(12*i,12*(i+1))) for i in range(71)]
    frames=tuple((w[i:i+2],w[i+2:i+4],[w[i+4:i+6],w[i+6:i+8]]) for i in range(13,69,8))
    def call(back):last(s,w[:4],w[4:7],[w[7:10],w[10:13]],back,frames)
    call(False);compare(s,w,y.T)
    a=s.t_count();m=s.next_mid;ops=s.ops.copy();pending=len(s.hmr_targets)
    phase=ag.phase_probe(s,852);after=s.ops.copy()
    call(True);assert not s.books
    r=ag.measurement(s,before,phase,ops,m,n,a,s.t_count()-a,after)
    assert a==4332 and r['return_T']==4518
    print('VERIFIED synthetic',n,n//4,s.t_count(),s.peak,pending,r['sign_lane_pairs'],flush=True)
    save('terminal',dict(physical=r,branch=n//4,input_sha=sha(x.T),output_sha=sha(y.T),pending=pending),
        'Independent inverse-map stress of the final recursive frame, arbitrary earlier payloads and spectators. No distribution or end-to-end score claim.')
if __name__=='__main__':main()
