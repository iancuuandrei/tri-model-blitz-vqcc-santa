# SPDX-License-Identifier: Apache-2.0
from snap import *
from repair160 import repair,BlockTarget
def deep(name,ex):
    basepath=Path(f'chem/C_{name}_1_16_{ex}')
    z=dict(np.load(basepath.with_suffix('.npz')))
    p=np.asarray(json.loads(basepath.with_suffix('.json').read_text())['p'])
    q=z['angle_words'];orig=q.copy()
    W,o,S,beta,base=basis(z);o=o.reshape(11,-1)
    model=types.SimpleNamespace(e=z['tree_edges'],base=base,g0=float(ref.UPPER_ENERGY-raw['core']+113*beta),M=BlockTarget())
    for i in range(3):
        rec=repair(q,W,model,p,420)
        z=update(z,angle_words=q,W=W,H2_I=o+W.sum(1))
        z,info=fit_w(z,160 if i==0 else 90)
        W,o,S,beta,base=basis(z);o=o.reshape(11,-1)
        y=xy(decode156(q,model.e),W)
        q[:76],r,loss=co.polish_one(base-mat(o.ravel()@y),q[:76],model.e,rounds=5,protected=np.zeros(75,bool))
        o=co.absorb_one(model,y,W,o,r,cut=.0177)
        z=update(z,angle_words=q,H2_I=o+W.sum(1))
        z,oi=fit_offset(z,14);o=z['H2_I']-W.sum(1)
        post=evaluate(z)
        assert np.array_equal(q[76:,70:],orig[76:,70:])
        tag=f'chem/deep_{name}_{ex}_{i}'
        np.savez(tag+'.npz',**z)
        g.safe_dump_json(tag+'.json',dict(post=post,moves=rec,offset=oi,fit=info,peak=cap()))
        print(tag,rec['accepted'],post,cap(),flush=True)
        del y;gc.collect()
if __name__=='__main__':
    for n in ('37','35'):deep(n,8)

