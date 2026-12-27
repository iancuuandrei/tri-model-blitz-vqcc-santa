# SPDX-License-Identifier: Apache-2.0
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
    mag=((u>>8)^(u>>30))>>6
    bits=cols(mag,5)+[u>>7&1,k&1]
    result=np.where(bits[5],F.cofactor1(*bits),F.cofactor0(*bits))
    exceptions=p[keep&(result!=(k>>1&1))]
    assert exceptions.tolist()==[253056,253057,253184]
    print('Off-domain carry exceptions checked separately by domain.py',exceptions.tolist())
    print('Signed lift checked',int(keep.sum()),'words in each direction')
def decode():
    k,q,p,u,y,r=words(np.arange(1,256,dtype=np.int64),'root')
    def term(bits,f):
        extra,quad=f
        assert not extra
        z=np.zeros_like(k)
        for group in quad:
            part=np.ones_like(k)
            for i in group:part&=bits[i]
            z^=part
        return z
    first,end,refine=specs()
    pre=cols(p,19)+cols(q-128,7)
    post=cols(y,25)+cols(q-128,3)+cols(r,2)
    assert np.array_equal(term(pre+[projection(pre)],first[0]),k>=8)
    assert np.array_equal(term(post,end),k>=8)
    for i,fn in enumerate([k!=9,k!=10]):
        for a,b in [(pre,first[1+i]),(post,refine[i])]:
            assert np.array_equal(term(a,b)[:63],fn[:63])
    print('Scale decoding checked all 255 plus both 63-row cofactors')
def substitutions():
    import runpy
    from core import Tape,K,ROOT
    from w23 import digit
    for extra in (1,2):
        c=Tape(36);c.alloc(14-extra)
        digit(c,list(range(6)),6)
        x=np.arange(128,dtype=np.int64)
        s=K.Sim(len(x),36);s.set_word(range(7),x)
        z=run(F.w23,dict(zip(F.w23['inputs'],cols(x,6))))[0]
        s.run(c.ops)
        assert np.array_equal(s.get_word(range(7)),x^(z<<6))
        assert not s.q[7:].any() and not s.sign.any()
        assert c.toffolis()==7-extra
    runpy.run_path(str(ROOT/'shears.py'),run_name='__main__')
if __name__=='__main__':prefix();carry();decode();substitutions()
