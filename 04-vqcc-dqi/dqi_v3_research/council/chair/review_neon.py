# SPDX-License-Identifier: Apache-2.0
"""Check the supplied double-trace witnesses and the deflated cofactor identity on #76 input pairs."""
from pathlib import Path
import os,json,sys
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
sys.path.insert(0,str(Path(__file__).resolve().parent))
import stress as s
from stress import p, np, S, M, mul, prod, plus, divide, poly, HERE
from trace_plan import SCAN, minimal_relations, bits
def paired():
    recorded=json.loads((HERE.parent/'neon/proof1_chien_relations_results.json').read_text())
    out={}
    for e in [5,9]:
        obj=recorded[f'y{e}_simultaneous_witness']
        vals=set()
        for x in range(4096):
            w=sum(((x&col).bit_count()%2)<<j for j,col in enumerate(obj['W_rows']))
            vals.add(w)
            pairmask=0
            for i in range(6):
                pairmask|=int(((w>>(i*2))&3)==0)<<i
            for i in (1,2):
                k=f'q{i}_'
                mask=sum(1<<j for j in obj[k+'pairs'])
                tr=M.trace(M.mul(obj[f'c{i}'],M.EXP[M.LOG[x]*e%4095] if x else 0))
                assert (tr^obj[k+'const']^((obj[k+'lin']&w).bit_count()%2)^((mask&pairmask).bit_count()%2))==0
        assert len(vals)==4096
        m1=set(obj['q1_pairs']);m2=set(obj['q2_pairs'])
        assert m1-m2 and m2-m1
        out[e]=dict(bijection=len(vals),trace_checks=8192,coefficients=[obj['c1'],obj['c2']])
    return out

def stats(e,k):
    # Independent suffix elimination. Pack odd exponents, only for the unweighted
    # full polynomial moment check; all even moments follow by squaring.
    piv={}; lanes=[-1]*k; found=0
    for i,x in enumerate(SCAN):
        packed=1
        for b in range(1,35*e+1,2):
            packed=(packed<<12)|M.EXP[M.LOG[x]*b%4095]
        start=i
        while packed:
            j=packed.bit_length()
            if j not in piv:piv[j]=(packed,start);break
            old,low=piv[j]
            if low<start:
                piv[j]=(packed,start)
                start=low
            packed^=old
        if not packed:
            candidates=[v for v in lanes if v<start]
            if candidates:
                lanes[lanes.index(max(candidates))]=i;found+=1
    return dict(binary_rank=len(piv),lanes=k,closures=found)
def cofactor(D):
    # Reconstruct the first column by applying the frame matrix to a length-two
    # column, in reverse order. Then check D' W = P^4 modulo D as polynomials.
    A,V=S[D[1::2]],S[D[::2]]
    g=V[-1];assert (A[-1]==1).all()
    B=(V^mul(A,g))[:-1]
    a,b=A,B;frames=[]
    for j,k in enumerate(s.ds):
        r,c=s.step(a,b,k);q,e=s.step(b,c,k)
        frames.append((r,q,poly([k,1,1])))
        a,b=c,e
    assert b[0].all()
    alpha=poly([1]);gamma=poly([])
    for r,q,f in reversed(frames):
        gamma=plus(prod(q,alpha),prod(f,gamma))
        alpha=plus(prod(f,alpha),prod(r,gamma))
    assert len(alpha)==17 and len(gamma)==16
    gam=plus(gamma,mul(alpha,g))
    W=np.empty((34,D.shape[1]),dtype=np.int32)
    W[::2]=mul(gam,gam)
    W[1::2]=mul(alpha,alpha)
    W=mul(W,p.I[mul(b[0],b[0])])
    q4=s.lift(mul(s.P[0],s.P[0]))
    q4=mul(q4,q4)
    check=plus(prod(s.lift(D[1::2]),W),q4)
    assert not divide(check,D)[1].any()
def main():
    out=paired()
    full={e:stats(e,7 if e in (5,9) else 14) for e in (3,5,9)}
    assert [v['closures'] for v in full.values()]==[259,53,28],full
    n=102400;seed=0x76D310
    rng=np.random.default_rng(seed)
    hist=np.bincount(rng.choice(36,size=n,p=p.weights()),minlength=36)
    assert not hist[:18].any()
    checks=0
    for t,count in enumerate(hist):
        for start in range(0,int(count),4096):
            D,N,xs,es=p.word_sample(t,min(4096,int(count)-start),rng)
            cofactor(D)
            checks+=D.shape[1]
    assert checks==n
    result=dict(VERIFIED=dict(paired=out,full_polynomial_schedules=full,cofactor_identity=checks,
         zero_leading_coefficient=0,weights_below_35=int(hist[:35].sum()),
         scope="fixed scan order, unshortened moments and regular monic #76 locator law; used the same cohort as front.py",
         seed=seed))
    print(result)
    (HERE/'review_neon.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=="__main__":main()
