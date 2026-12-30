# SPDX-License-Identifier: Apache-2.0
"""One native CPU worker for imported controls and tight one-body refits."""
import recover as re
from recover import *
P106=ROOT.parent/'chem_v9_106_gpu_v9_locking_strike'/'exports'/'15_95_29_margin.npz'
P111=ROOT.parent/'chem_v9_111_gpu_15x95_deepfollowers_and_24x63'/'exports'/'15_95_29_F03_target_retag_three181_1.npz'
def mark(name,x,q,e,w,o):
    m=re.screen(x,q,e,w,o)
    path=export(name,q,e,w,o)
    log('endpoint',name=path.stem,sha256=sha(path),**m)
    return m
def run(path,tag,digest):
    assert sha(path)==digest
    with np.load(path) as a:
        q,e,w=a['angle_words'],a['tree_edges'],a['W']
        o=a['H2_I']-w.sum(1)
    x=re.rawmodel(e)
    mark(tag+'_import',x,q,e,w,o)
    pat=audit(q)['M16']
    for i,eta in enumerate((7.5e-7,1.3e-6,2.1e-6,3.e-6)):
        H=x.base-full(o.ravel()@co.tensor(co.decode(q[N:],e),w))
        # Never change an angle involved in the historical three-follower code.
        if tag=='margin':
            one=q[:N].copy()
            loss=ob.evaluate(one,e,H)[0]
            for m,T in enumerate((0.,1.4e-7,5.e-8)):
                a,_,_=ob.anneal(one,e,np.zeros((N,5),int),ob.plan(0),H,90,60,T,T*.007,9123+i*5+m)
                a,err,_=ob.anneal(a,e,np.zeros((N,5),int),ob.plan(0),H,36,90,seed=4321+i*3+m)
                if err<loss:one,loss=a.astype('u1'),err
            q[:N]=one
        w,o,st=co.fit(x,q,w,o,420,26.,eta,.01934 if tag=='margin' else .01973)
        assert audit(q)['M16']==pat
        m=mark(tag+'_fit'+str(i),x,q,e,w,o)
        if max(m['e1_mHa'],m['e2_mHa'])<=19.96 and m['lambda_eff']<=46.939:break
        assert peak()<850000000
if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and os.environ['COUPLED_GPU']=='0'
    run(P106,'margin','7cc996d40002f09a73468bf49609409c58b189c94b40ec643f9059f5100278ae')
    run(P111,'three','bcb4886eb49dfc02598baa98b6f0e7af38f62342694351403b0167bd2e894791')
    log('cpu_end',worker='controls')
