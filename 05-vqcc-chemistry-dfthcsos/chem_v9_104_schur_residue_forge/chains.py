# SPDX-License-Identifier: Apache-2.0
"""Carrier-compatible physical table tests on supplied real directions."""
from limits import cpu
cpu()
from fixtures import *
from shared_residue import *
from schur_fast import derivatives,schur_numpy
from onebody_residue import assign
import json,time
SPDX='# SPDX-License-Identifier: Apache-2.0'

def carrier_code(count):
    # First 76 rows use the certified bank chart. Extend deterministically.
    a=np.arange(count)//16
    bank=(a[:,None]>>np.arange(5))&1
    bank[:80]=parity(np.load(FILES['100'])['angle_words'][0:80,:5])
    return bank

def stiffness(u,w,e):
    scores=[]
    for group,W in zip(u,w):
        v,du=derivatives(group,e)
        scores.append(schur_numpy(v,W,du).clip(min=0))
    return np.vstack(scores)

def test(name):
    t=time.perf_counter()
    u,w,e,q,args,ec=load(name)
    H=dm.build_h1_prime(*args)
    del args
    rows=u.reshape(-1,len(e)+1)
    carrier=carrier_code(len(rows)+76)
    s=stiffness(u,w,e)
    info={}
    order=None
    for level in (70,20,40,90,'mixed'):
        # 70 flat = 8 batches of 5 words with 2 shared bits.
        # Mixed profile starts with three one-bit relations.
        levels=plan(70,levels=[1,1,1,2,2,2,2,3]) if level=='mixed' else plan(level)
        ans=optimize(rows,e,s,carrier[76:],levels,passes=1 if level in (70,'mixed') else 0,
                     initial=order)
        if level==70:order=ans['order']
        E=validate(ans['edges'])
        one,_=assign(H,E,carrier[:76],levels)
        words=np.vstack((one,ans['words']))
        audit=check(words,levels,carrier)
        assert np.array_equal(parity(words),parity(words[::16,:5])[np.arange(len(words))[:,None]//16,np.arange(75)%5])
        x,_,mid=chart(rows,E,carrier[76:])
        v=dm.reconstruct_u_vectors((x+mid)/64,E)
        err=float(np.max(np.minimum(np.max(abs(v-rows),1),np.max(abs(v+rows),1))))
        assert err<1e-12
        active=depths(levels)>0
        assert np.all((ans['words'][:,active]-ans['residues'][:,np.arange(75)[active]%5])%
                      (1<<depths(levels)[active])==0)
        dest=f'chain_{name}_{level}.npz'
        np.savez(dest,license=SPDX,words=words.astype('uint8'),tree_edges=E,levels=levels,
                 carriers=carrier,order=ans['order'],bits=7)
        info[str(level)]=dict(**audit,weighted_before=ans['before'],weighted_after=ans['after'],
                              unquantized_chart_error=err,sha256=digest(dest),levels=levels.tolist())
        print(name,level,audit,ans['before'],ans['after'],peak(),flush=True)
    return dict(shape=list(w.shape),seconds=time.perf_counter()-t,checks=info,peak_bytes=peak())

if __name__=='__main__':
    data={'license':SPDX}
    for name in ('T212','100','60'):
        data[name]=test(name)
        Path('chains.json').write_text(json.dumps(data,indent=2))
