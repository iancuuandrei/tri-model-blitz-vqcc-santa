# SPDX-License-Identifier: Apache-2.0
# Modified for the December 2026 VQCC inverse square root research release.
"""Check symbolic product programs against independent arithmetic predicates."""
import numpy as np
import formulae as F
from folded import correction
from scale import specs,projection,cols
from oracle import words

def xor(xs,indices):
    y=np.zeros_like(xs[0])
    for j in indices:y^=1 if j<0 else xs[j]
    return y
def run(p,args):
    w=[args[k] for k in p['inputs']]
    for node in p['gates']:w.append(xor(w,node['left'])&xor(w,node['right']))
    return [xor(w,out) for out in p['outputs']]
def prefix():
    v=np.repeat(np.arange(128,dtype=np.int64),256)
    u=np.tile(np.arange(-128,128,dtype=np.int64)*4096,128)
    d=257+2*v
    use=(u<=(1<<27)//(d-1)+16)&(u+4095>=-(1<<27)//(d+1)-16)
    v,d,u=v[use],d[use],u[use]
    bits={f'q{15+i}':v>>i&1 for i in range(7)}
    bits.update({f'v{i}':v>>i&1 for i in range(7)})
    acc=(1<<27)+u
    for t in range(18,10,-1):
        bits[f'w{t+9}']=(acc>=0).astype(np.int64)
        bits[f'r{t}']=acc>>23&1
        acc-=np.where(acc>=0,d<<t,-(d<<t))
    for k in ['w22','w23','w24','q18','q19','q20']:
        assert np.array_equal(run(getattr(F,k),bits)[0],bits[k]),k
    assert np.array_equal(run(F.w24b,bits)[0],bits['w24'])
    for t in (16,15,14):
        got=run(getattr(F,'frame'+str(t)),bits)[0]
        assert np.array_equal(got,bits[f'w{t+9}']^bits[f'w{t+10}'])
    a=[bits[k] for k in F.w23['inputs']]
    r,s,t=F.high_forms(*a)
    i,j=(xor(a,q)^b for q,b in F.selectors)
    assert np.array_equal(r^(i&(s^(j&t))),bits['w23'])
    print('Prefix bins',len(v))
def carry():
    p=np.arange(-262144,262144,dtype=np.int64)
    t=p>>7;u=2*p+correction()[t+2048]
    keep=(u<524288)&(u>=-524288)&((u^p)>=0)
    k=(u>>8)-t
    for z in [t,u>>8]:
        r=(z^(z>>15))>>8
        q=dict(zip(F.lift_neg['inputs'],cols(k,2)+cols(r,3)))
        lo,hi=run(F.lift_neg,q)
        assert np.all(((lo+hi*2)==((-k>>2)&3))[keep])
    from residue import carry_pair
    xs=cols(((u>>8)^(u>>23))>>6,5)+[k&1]
    ref0,refd=[run(prog,dict(zip(prog['inputs'],xs)))[0] for prog in (F.res_f0,F.res_d)]
    s=(u>>7)&1
    for j in (2,3,4):xs[j]=xs[j]^s
    a,b=run(carry_pair,dict(zip(carry_pair['inputs'],xs)))
    got=a^((s^1)&b)
    assert np.array_equal(got[keep],(ref0^(s&refd))[keep])
    delta=got^(k>>1&1)
    assert p[keep&(delta!=0)].tolist()==[253056,253057,253184,253312]
    for j in (2,3,4):xs[j]=xs[j]^s
    h0=xs[4]^xs[5]^got^((xs[3]^xs[5]^got)&(xs[2]^xs[5]^a))
    h1=xs[4]^xs[5]^got^(xs[4]&(xs[5]^got))
    fit=(h0==(-k>>2&1))&(h1==(-k>>3&1))
    assert np.all(fit[keep&(delta==0)])
    print('Carry exceptions checked separately against the full domain',p[keep&(delta!=0)])
    print('Signed lift checked',int(keep.sum()),'words in each direction')
def decode():
    from exception import adjust_pre_div2
    from scale import _mask_eval
    x=np.arange(1,256,dtype=np.int64)
    k,q,p,D_in,k_orig=adjust_pre_div2(x)
    u=2*p+correction()[(p>>7)+2048]
    from numeric import main
    from idle import adjusted
    y,r=adjusted(q,u,k)
    def term(bits,f):
        extra,quad=f
        assert not extra
        z=np.zeros_like(k)
        for group in quad:
            part=np.ones_like(k)
            for i in group:part&=bits[i]
            z^=part
        return z
    (tree,fi),end,refine=specs()
    pre=cols(D_in&((1<<18)-1),18)+cols(q-128,7)
    post=cols(y,25)+cols(q-128,3)+cols(r,2)
    from scale import low_carries
    pre+=low_carries(pre)
    hi=projection(pre,fi)
    assert np.array_equal(hi[:63],(k_orig[:63]!=9).astype(int))
    X_pre=np.column_stack([np.ones(255,dtype=np.int64)]+pre)
    (w2_0,q0),(L0_base,w2_1,q1_pre)=tree
    def eval_q(q):
        L0,La,Lb=q
        return _mask_eval(X_pre,L0)^(_mask_eval(X_pre,La)&_mask_eval(X_pre,Lb))
    g9=(1-hi)&(_mask_eval(X_pre,w2_0)&eval_q(q0))
    g8=hi&(_mask_eval(X_pre,L0_base)^(_mask_eval(X_pre,w2_1)&eval_q(q1_pre)))
    assert np.array_equal(g9,(k_orig==9).astype(int))
    assert np.array_equal(g8,(k_orig==8).astype(int))
    q1,q2=end
    assert np.array_equal(term(post,q1)&term(post,q2),k>=8)
    assert np.array_equal(term(post,refine[0])[:63],(k[:63]!=9).astype(int))
    print('Scale decoding checked all 255 rows (PRE 5-product split using three existing carries + POST Q1 and cubic Q2 + 63-row cofactors)')
if __name__=='__main__':prefix();carry();decode()
