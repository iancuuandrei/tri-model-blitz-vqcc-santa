# SPDX-License-Identifier: Apache-2.0
from joint import *
from repair160 import repair
def continue_one(name):
    z=dict(np.load('chem/opt_deep_'+name+'_8_2_1.npz'));q=z['angle_words']
    p=np.asarray(json.loads(Path('chem/C_'+name+'_1_16_8.json').read_text())['p'])
    ref0=q.copy()
    for i in range(4):
        W,o,S,beta,base=basis(z)
        rm=types.SimpleNamespace(e=z['tree_edges'],base=base,g0=float(ref.UPPER_ENERGY-raw['core']+113*beta),M=BlockTarget())
        rec=repair(q,W,rm,p,620)
        z=update(z,angle_words=q)
        z,fit=solve(z,.0185,180)
        W,o,S,beta,base=basis(z);e=z['tree_edges']
        y=xy(decode156(q,e),W)
        q[:76],r,loss=co.polish_one(base-mat(o@y),q[:76],e,rounds=5,protected=np.zeros(75,bool))
        o=co.absorb_one(rm,y,W,o.reshape(11,-1),r,cut=.0177)
        z=update(z,angle_words=q,H2_I=o+W.sum(1))
        assert np.array_equal(q[76:,70:],ref0[76:,70:])
        post=evaluate(z)
        tag='chem/opt_next_'+name+'_'+str(i)
        np.savez(tag+'.npz',**z)
        g.safe_dump_json(tag+'.json',dict(post=post,moves=rec,fit=fit,peak=cap()))
        print(tag,rec['accepted'],post,cap(),flush=True)
        del y;gc.collect()
if __name__=='__main__':
    for name in sys.argv[1:]:continue_one(name)

