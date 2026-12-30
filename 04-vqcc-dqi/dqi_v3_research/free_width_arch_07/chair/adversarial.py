# SPDX-License-Identifier: Apache-2.0
"""All eight actual degrees at the seventh pivot, plus controls whose
local data agree exactly, over all nonzero field scalings. Distinct from
the common 103078 trajectories. Each prefix extended on 18 known nodes."""
from local7 import *
import fixed,combined,causal
from chain import choose
from rows35 import wire_layout
from astra_bound import check as audit

def realize(P):
    audit0=audit.realize(P)
    nodes=np.asarray(audit0['nodes'],dtype=np.int32)
    weights=np.array(audit0['weights'],np.int32).T
    S=blank(70,P.shape[1])
    for i in range(70):
        S[i]=np.bitwise_xor.reduce(weights,axis=0)
        weights=mul(weights,nodes[:,None])
    eq(S[:18],P)
    return S
def poly_rows(flags):
    # L_i=1, binary M_i. A new constant value of M8 separates the
    # three sets up to scaling, and M9 is fixed.
    d,q=1,0
    for i in range(7):
        d,q=d^((d<<1) if flags>>i&1 else 0)^(q<<2),d
    return d,q
def generate():
    reps={}
    for x in range(128):
        d,q=poly_rows(x);reps.setdefault(d.bit_length()-1,(x,d,q))
    assert set(reps)==set(range(8))
    def coeff(i,x):return np.array([(x>>r)&1 for r in range(i+1)],np.int32)[:,None]
    P=[]
    for p0 in range(8):
        mask,d,q=reps[p0]
        for beta in (2,3,4):
            a=coeff(7,d);b=coeff(6,q)
            for m in (beta,1):
                y=prod(a,np.array([[1],[m]],np.int32))
                y[2:]^=b;a,b=y,a
            u=a[:0]
            for i in range(9):a,b,u=ag.backward(a,b,u,1)
            assert len(a)==1 and (a==1).all() and len(u)==18
            P.append(u)
    witness=read(HERE7/'astra_bound'/'receipt.json')['VERIFIED']['counterexamples']['supplied_control']
    data=witness['completion']
    weights=np.array(data['weights'],np.int32).T
    Z=blank(18,2)
    for i in range(18):
        Z[i]=np.bitwise_xor.reduce(weights,axis=0)
        weights=mul(weights,np.array(data['nodes'])[:,None])
    seed=realize(np.hstack(P+[Z[:,:1]]))
    lam=np.arange(1,4096,dtype=np.int32)
    result=blank(70,26*len(lam))
    for j in range(25):result[:,j*4095:(j+1)*4095]=mul(seed[:,j:j+1],lam)
    # c=0 branch. The first 18 local sources must equal the array
    # representing D7,D6,T of the preceding active group under scaling.
    # B is unchanged, A scales by 1/lambda, T by lambda.
    _,steps=wire_layout();a,b,h=steps[7]
    slots=[reg[0]//12 for reg in a]
    old=Z[:,1]
    factors=np.zeros((18,3),np.int32)
    for k in range(18):
        col=1 if k+1 in slots else (2 if k>=14 else 0)
        factors[k,col]=old[k]
    basis=realize(factors)
    result[:,-4095:]=basis[:,:1]^mul(basis[:,1:2],I[lam])^mul(basis[:,2:],lam)
    src=np.zeros((result.shape[1],71),np.uint16)
    src[:,:70]=result.T
    for pos,u in pieces(src,4096):src[pos:pos+len(u[0]),70]=9*choose(u[:70],9)
    assert (src[:-4095,70]==9).all() and not src[-4095:,70].any()
    assert len(np.unique(src[:,:18],axis=0))==len(src)
    return src,slots,reps
def main():
    check6()
    src,slots,reps=generate()
    z=fixed.refs(src)
    frame=z[2][7,7]
    p=7-np.argmax(frame[:-8190,slots[::-1]]!=0,axis=1)
    eq(p,np.repeat(np.arange(8),3*4095))
    u,v=slice(-8190,-4095),slice(-4095,None)
    eq(frame[u,:15],frame[v,:15]);eq(src[u,14:18],src[v,14:18])
    assert (frame[u,15]!=0).all() and not frame[v,15].any()
    end=z[2][9,9]
    assert (end[u,:19]!=end[v,:19]).any(axis=1).all()
    raw=fixed.test(z,'prefix',combined.Combined(False))
    del z
    z,h=causal.frames(src)
    direct=fixed.test(z,'fixed',combined.Combined(True))
    del z
    assert raw['output_sha']==direct['output_sha']
    for k,a in [('prefix',raw),('fixed',direct)]:
        b=rec7('combined')['VERIFIED'][k]
        for name in ('forward_ops','return_ops','peak_Q','counted_both_T'):assert a[name]==b[name]
    done7('adversarial',dict(binary_representatives=reps,distinct_inputs=len(src),minimum_each_degree=3*4095,
        active_by_degree=np.bincount(p).tolist(),control_pairs=4095,conditional_output_changes=4095,
        prefix=raw,fixed=direct,
        scope='Synthetic supplemental fixtures on 18 nonzero nodes. The first 98280 cover every degree. The other 8190 test activation with the same 19 local words. Suffixes can differ. The packet also distinguishes the controls.'),
        dict(full_T=None,complete_Q=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
