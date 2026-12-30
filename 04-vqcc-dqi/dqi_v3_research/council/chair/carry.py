# SPDX-License-Identifier: Apache-2.0
"""Can the S1 carry be recovered from a scalar norm and the heads by affine maps?"""
from pathlib import Path
import sys,os,json,collections
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
sys.path.insert(0,str(Path(__file__).resolve().parent))
import front as f
from front import p,M,v,km,ki,view,np,mul,HERE,word_sample
from aligned import rank
def bits(vs):
    return [int.from_bytes(np.packbits((v>>j)&1,bitorder="little"),"little") for v in vs for j in range(12)]
def independently(H,a,swap):
    den=view(H[2*a-1],a)
    unit=np.zeros_like(den);unit[0]=1
    n,d=np.where(swap,den,unit),np.where(swap,unit,den)
    for j in reversed(range(2*a-1)):
        k=M.kappa(a)^M.kappa((j+1)//2)
        n,d=d,mul(k,n)^km(view(H[j],a),d)
    return d
def main():
    seed=0x76D310;n=102400
    rng=np.random.default_rng(seed)
    hist=np.bincount(rng.choice(36,size=n,p=p.weights()),minlength=36)
    assert not hist[:18].any()
    ct=collections.Counter();ranks={}
    for t,count in enumerate(hist):
        for start in range(0,int(count),4096):
            batch=min(4096,int(count)-start)
            D,N,xs,es=word_sample(t,batch,rng)
            tape=[]
            H,A,B=f.S1(xs,es,tape)
            c=np.zeros_like(H[0]);c[0]=1
            q=c.copy()
            for a in range(3,17):
                n0,swap=tape[a-1]
                # #76 resets through 2, takes reciprocal carries at 3..15, direct carry at 16.
                c=km(c,n0)
                if a<16:c=ki(c)
                assert c.any(axis=0).all()
                # Obtain 1/n0 from the inverse continued-fraction walk on heads alone plus swaps.
                w=independently(H,a,swap)
                q=km(ki(q),w) if a<16 else km(q,ki(w))
                assert np.array_equal(c,q)
                ct['verified_transition_words']+=batch
            norm=mul(c[0],c[0]^c[1])^mul(2048,mul(c[1],c[1]))
            assert norm.all()
            ct['shots']+=batch
            ct['lo_zero']+=int((c[0]==0).sum())
            ct['slot31_flag']+=int(tape[-1][1].sum())
            if t==35 and not start:
                # A finite full-rank set suffices to refute ANY affine identity on all regular inputs.
                cols=bits([w for head in H for w in head]+[A[0],A[2],B[0],B[2],norm])
                cols+=[(1<<batch)-1]
                cols+=[int.from_bytes(np.packbits(x,bitorder='little'),'little') for x in [c[0]==0,*[fl for _,fl in tape]]]
                pre=rank(cols);post=rank(cols+bits(c))
                assert post-pre==24
                ranks=dict(weight=t,rows=batch,affine_control_rank=pre,plus_carry_rank=post,increment=post-pre)
    assert ct['shots']==n
    result=dict(VERIFIED=dict(scope="normalized regular S1 word model with #76 reset and reciprocal choices, no quantum circuit",
        seed=seed,counts=dict(ct),rank_witness=ranks,norm_fiber_size=4097,
        limitation="Excludes affine reconstruction from these data. Nonlinear functions of the heads remain possible."),
        PROJECTED=dict(build_eligible=False))
    print(result)
    (HERE/'carry.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=="__main__":main()
