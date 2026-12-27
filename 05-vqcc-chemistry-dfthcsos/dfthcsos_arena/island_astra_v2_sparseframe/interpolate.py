"""Sub-grid projector interpolation by a positive mixture of unit vectors."""
import json
from pathlib import Path
import numpy as np
from mathframe import N,reference,sample,decode,encode,gram_error,metric,one_descent,OFF

def lift(z,w,tree,bits,seed):
    # q is either floor(z/L) or ceil(z/L). Each coordinate has exactly
    # z mod L upward choices among the L children. The first derivative cancels.
    L=1<<(10-bits)
    rng=np.random.default_rng(seed)
    perm=np.argsort(rng.random((len(z),N-1,L)),axis=2)
    raw=z[:,:,None]//L+(perm<z[:,:,None]%L)
    raw=raw.swapaxes(1,2).reshape(-1,N-1)
    raw=encode(decode(raw,tree,bits),tree,bits)
    weight=np.repeat(w/L,L,axis=1)
    return raw,weight

def attempt(source,bits,seed,tag,t,h0,g0):
    _,w,o,tree=sample(source)
    raw=np.load(source)['angle_words'][N:]
    z,wnew=lift(raw,w,tree,bits,seed)
    u=decode(z,tree,bits).reshape(*wnew.shape[:2],N)
    m,h,d,q=metric(h0,g0,u,wnew,o)
    one,info=one_descent(h,d,q,tree,bits,12)
    err=gram_error(t,u,wnew)
    m.update(info,error_2=err,shape=list(wnew.shape),bits=bits,rows=len(z)+N,seed=seed,
             source=source,passes_coefficients=bool(info['error_1']<.02 and err<.02),
             dictionary=len(np.unique(z,axis=0)))
    m['numeric_gates']=bool(m['passes_coefficients'] and m['Lambda']>49 and 3.914898<m['E_gap']<2*m['Lambda'])
    print(m,flush=True)
    if m['numeric_gates']:
        with np.load(OFF/'verifiers/dfthcsos/FeMoCo76o113e.fixed_shifts.npz') as data:
            np.savez(tag+'.npz',U=u,W=wnew,H2_I=o+wnew.sum(1),tree_edges=tree,bits=bits,angle_words=np.vstack([one,z]),
                     H1_I=data['H1_I'],Hsym_lower=data['Hsym_lower'])
    return m

def main():
    t,h,g=reference();out={}
    for bits in (9,8):
        for i,src in enumerate(('refined.npz','rank_34_0.npz')):
            tag=f'lift{bits}_{i}'
            out[tag]=attempt(src,bits,9331+i,tag,t,h,g)
            Path('lift.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':main()
