# SPDX-License-Identifier: Apache-2.0
"""A reciprocal pair pivot that preserves both 6-bit norms until the
controlled exchange. Pay the inverse identity from the new norm directly.
Uses the member's published coefficient interpolation as a separate unit."""
from common import *
from astra_gauge import check as ag
from pivot import g,xorprod,payprod,inv_into,add
from chart import pack,equal
from pair import cswap
def norm_on(sim,x,k):
    basis=g.quad_basis(k)
    sim.apply_linear(x,basis['to_ops'])
    lo,hi=x[:k//2],x[k//2:]
    n=sim.alloc(k//2)
    xorprod(sim,lo,hi,n)
    for src,col in zip((lo,hi),g.norm_cols(k//2,basis['delta'])):sim.xor_linear_cols(src,n,col)
    sim.apply_linear(x,basis['from_ops'])
    return n
def norm_off(sim,x,n):
    k=len(x)
    basis=g.quad_basis(k)
    sim.apply_linear(x,basis['to_ops'])
    sim.erase_norm_hmr(x[:k//2],x[k//2:],n,basis['delta'],k//2)
    sim.apply_linear(x,basis['from_ops'])
def conjugate(sim,x,factor,erase=None):
    k=len(x);basis=g.quad_basis(k)
    sim.apply_linear(x,basis['to_ops'])
    lo,hi=x[:k//2],x[k//2:]
    add(sim,hi,lo)
    if erase is None:
        z=sim.alloc(k);f=xorprod
    else:
        sim.apply_linear(erase,basis['to_ops'])
        z=sim.hmr(erase);f=payprod
    f(sim,lo,factor,z[:k//2]);f(sim,hi,factor,z[k//2:])
    if erase is None:sim.apply_linear(z,basis['from_ops'])
    else:sim.settle(z)
    add(sim,hi,lo)
    sim.apply_linear(x,basis['from_ops'])
    return z
def small_norm_inv(sim,n,erase=None):
    b=norm_on(sim,n,6)
    u,done=inv_into(sim,b)
    out=conjugate(sim,n,u,erase)
    done();norm_off(sim,n,b)
    return out
def pivot(sim,on,x,y):
    # At entry n=N(x), r=N(x)^-1 = N(1/x). They trade places with x.
    n=norm_on(sim,x,12)
    r=small_norm_inv(sim,n)
    inv=conjugate(sim,x,r)
    v=sim.alloc(12)
    ag.times_square(sim,inv,y,v)
    for i,j in [(x,inv),(n,r),(y,v)]:cswap(sim,on,i,j)
    ms=sim.hmr(v);ag.times_square(sim,inv,y,ms,True);sim.settle(ms)
    # After the conditional exchange the very same identities remain true.
    conjugate(sim,x,r,inv)
    small_norm_inv(sim,n,r);norm_off(sim,x,n)
def one(z,flag,reference):
    b=len(flag)
    assert not np.any((flag!=0)&(z[0]==0))
    sel=int.from_bytes(np.packbits(flag,bitorder='little').tobytes(),'little')
    sim=g.ExactGateSim(pack(z)+[sel],b,36,853);before=sim.v.copy()
    def step():
        start=sim.t_count()
        pivot(sim,24,list(range(12)),list(range(12,24)))
        sim.check_clean();assert sim.t_count()-start==147,(sim.ops,sim.t_count()-start)
    step();equal(sim,[list(range(12)),list(range(12,24))],reference)
    assert sim.v[24]==sel
    ops=sim.ops.copy();mid=sim.next_mid
    phase=ag.phase_probe(sim,25);after=sim.ops.copy()
    step()
    out=ag.measurement(sim,before,phase,ops,mid,b,147,147,after)
    assert out['peak_Q']==889
    out.update(active=pop(flag>0),zero_input=pop(z[0]==0),active_zero=pop((z[0]==0)&(flag!=0)),
        input_sha=fingerprint(z),out_sha=fingerprint(reference),flag_sha=sha(flag))
    return out
def fixtures(src):
    # Obtain every visited pivot from a separate normalized recurrence,
    # including longer steps as negative controls. Fold the scale by hand.
    X=[];Y=[];T=[];h2=0
    for pos,s in pieces(src,4096):
        w=blank(70,s.shape[1]);lev=np.zeros(s.shape[1],np.int32)
        scale=np.ones(s.shape[1],np.int32)
        for ids,_,d,_,q,e in packets(s):
            w[:,ids]=join(d,q,e);lev[ids]=len(q)
        seen=np.zeros(s.shape[1],bool)
        for m in range(35):
            ix=np.flatnonzero(lev==m)
            if not len(ix):continue
            d,q,e=unpack(w[:,ix],m)
            for s0,sel in groups(first(e)):
                h=s0+1;ind=ix[sel]
                if s0==len(e):
                    # Only include a terminal bypass when no step was visited.
                    extra=ind[~seen[ind]]
                    if len(extra):
                        X.append(np.zeros(len(extra),np.int32));Y.append(np.zeros(len(extra),np.int32));T.append(np.zeros(len(extra),np.uint16))
                        seen[extra]=True
                    continue
                x,y=mul(e[:2,sel],scale[ind])
                X.append(x);Y.append(y);T.append(np.full(len(ind),int(h==1),np.uint16))
                h2+=int(h>1)*len(ind);seen[ind]=True
                a,b,v=push(d[:,sel],q[:,sel],e[:,sel],h)
                new=I[mul(scale[ind],e[s0,sel])]
                if h==1:
                    eq(new,I[x]);eq(mul(a[1],new),mul(y,sq(new)))
                w[:,ind]=join(a,b,v);lev[ind]=m+h;scale[ind]=new
        # A terminal degree of 35 cannot be an initial cut.
        assert seen.all()
    return np.vstack((np.concatenate(X),np.concatenate(Y))).astype(np.uint16),np.concatenate(T),h2
def expected(z,flag):
    x,y=z
    a=I[x];b=mul(sq(a),y)
    return np.where(flag[None]>0,np.stack((a,b)),z).astype(np.uint16)
def main():
    src=source()
    table={}
    x=np.arange(4096,dtype=np.uint16)
    z=np.stack((np.tile(x,2),np.tile((37*x+61)%4096,2))).astype(np.uint16)
    flag=np.repeat(np.arange(2,dtype=np.uint16),4096)
    flag[z[0]==0]=0
    table['direct_control']=one(z,flag,expected(z,flag))
    for k,data in [('designed',extras()),('historical',src[102400:]),('weighted',small(src[:102400]))]:
        z,flag,h2=fixtures(data)
        row=one(z,flag,expected(z,flag))
        row['jump_over_one']=h2;row['sources']=len(data)
        table[k]=row
        print('VERIFIED reciprocal pivot',k,len(data),row['rows'],row['active'],row['jump_over_one'],row['sign_lane_pairs'],flush=True)
    if '--fast' in sys.argv:return
    assert table['weighted']['active']==1335199 and table['weighted']['jump_over_one']==302
    assert table['historical']['active']==188 and table['designed']['active']==3220
    fee=read(HERE3/'astra_gauge'/'receipt.json')['PROJECTED']['each_T']
    assert fee['gauge_rows_and_edges']==29082
    row_T=fee['gauge_rows_and_edges']-17*(168-147)
    joined=2*(row_T+403*42)
    assert joined==91302
    done3('pivot_scale',dict(scope='Physical controlled two-word reciprocal on each visited right pivot independently, with 853 live qubits. Alpha, quotient construction and tail block are separate. The full-field test checks a fixed y for each x and enables only nonzero x. A zero x must bypass.',
        weighted=102400,historical=14,source_hash=sha(src),cohorts=table,
        total_HMR=sum(v['sign_lane_pairs'] for v in table.values()),prior_T_each=168,new_T_each=147),
        dict(rows_and_edges_T_each=row_T,joined_T=joined,whole_B=whole3(joined),margin_300_T=budget3()-joined,
            margin_290_T=budget3(889,290)-joined,net_saving=None,new_score=None,build=False))
if __name__=='__main__':main()
