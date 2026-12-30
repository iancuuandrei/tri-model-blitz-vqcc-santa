# SPDX-License-Identifier: Apache-2.0
"""One-body feasibility runs on the fixed physical two-body targets."""
from limits import cpu
cpu()
from fixtures import *
from onebody_residue import solve
from shared_residue import chart,plan,suffix_order,check,parity
import time,json
SPDX='# SPDX-License-Identifier: Apache-2.0'

def run(name,bits,stages,rounds=210,tag=''):
    u,w,e,q,args,ec=load(name)
    h,S,beta,ne,o,X=args
    H=dm.build_h1_prime(*args)
    v,V=np.linalg.eigh(H)
    carrier=parity(np.load(FILES['100'])['angle_words'][:76,:5]).astype(int)
    # Isolate one-body feasibility: retain each tree's noncommuting order,
    # prioritize incoming one-body energy for suffix selection.
    _,sq,_=chart(V.T,e,carrier,bits)
    e=e[suffix_order(e,v**2@sq)]
    base=UPPER-ec+ne*beta
    prev=None
    for relations in stages:
        t=time.perf_counter()
        levels=plan(relations)
        z,Hfit,offset,loss,trace=solve(H,e,carrier,levels,bits,prev,104+relations,
                                   rounds,(w,o,X,base))
        rows=dm.reconstruct_u_vectors(z/(1<<(bits-1)),e)
        ans=metrics(rows,w,(h,S,beta,ne,offset,X),ec)
        assert abs(ans['e1_mHa']-loss*1000)<1e-7
        assert ans['lambda_eff']<46.95 and ans['E_gap']>3.914898
        prev=z
        info=check(z,levels,carrier,bits)
        dest=f'{tag}one_{name}_{bits}_{relations}'
        np.savez(dest+'.npz',license=SPDX,words=z.astype('uint8'),edges=e,carrier=carrier,
                 levels=levels,H2_I=offset+w.sum(1),native_offset=offset,bits=bits)
        obj=dict(license=SPDX,name=name,bits=bits,relations=relations,**ans,**info,
                 fixed_offset_best_mHa=1000*min(x[0] for x in trace[:5+int(relations!=stages[0])]),
                 offset_norm=float(np.linalg.norm(offset-o)),seconds=time.perf_counter()-t,
                 rounds=rounds,peak_bytes=peak(),sha256=digest(dest+'.npz'))
        Path(dest+'.json').write_text(json.dumps(obj,indent=2))
        print(dest,ans['e1_mHa'],ans['lambda_eff'],ans['E_gap'],obj['offset_norm'],obj['seconds'],peak(),flush=True)
if __name__=='__main__':
    for name in sys.argv[1].split(','):
        for bits in map(int,sys.argv[2].split(',')):
            run(name,bits,list(map(int,sys.argv[3].split(','))),int(sys.argv[4]))
