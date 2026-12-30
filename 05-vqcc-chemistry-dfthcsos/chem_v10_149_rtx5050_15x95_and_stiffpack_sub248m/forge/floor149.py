# SPDX-License-Identifier: Apache-2.0
# Smooth continuation followed by exact scaling of each column and offset.
import os,sys,ctypes as ct
os.environ['CUDA_VISIBLE_DEVICES']=''
assert ct.windll.kernel32.SetProcessWorkingSetSizeEx(ct.c_void_p(-1),ct.c_size_t(2<<20),ct.c_size_t(710000000),4)
from polish147 import *
def floor():
    z=dict(np.load('compiled/H1fit/submission.npz'));q=z['angle_words'];e=z['tree_edges'];w=z['W'];o=z['H2_I']-w.sum(1)
    raw=re.rawmodel(e)
    alpha=16.
    co.AIM=3.9148986
    best=float('inf')
    for j,(eta,eps,n,cut) in enumerate([(130,4e-6,205,.01982),(145,1.6e-6,230,.019845),(170,7e-7,290,.01983),(155,3e-7,260,.01981),(120,1.3e-7,295,.019805)]):
        model=co.Coupled(raw,dict(z,W=w,H2_I=o+w.sum(1)))
        model.metric(alpha,.0004)
        def fg(x):return model.evaluate(x,alpha,cut,eta*1e-6,eps)
        res=minimize(fg,model.x0,jac=True,method='L-BFGS-B',options=dict(maxiter=n,maxls=34,maxcor=16,gtol=1.e-10,ftol=1.e-15))
        w,o,st=model.evaluate(res.x,output=True)
        w,o=polish(w,o,80)
        m=re.screen(raw,q,e,w,o)
        print('floor',j,eta,m,peak(),flush=True)
        if m['e1_mHa']>19.99:alpha*=1.6
        elif m['e1_mHa']<19.92:alpha*=.85
        path=ROOT.parent/'exports'/f'floor{j}.npz'
        np.savez(path,**dict(z,W=w,H2_I=o+w.sum(1)))
        save(path.with_suffix('.json'),dict(metrics=m,peak=peak(),sha256=sha(path)))
        if max(m['e1_mHa'],m['e2_mHa'])<=19.999 and m['lambda_eff']<best:
            best=m['lambda_eff']
            save(ROOT.parent/'receipts/floor.json',dict(path=path.name,metrics=m))
if __name__=='__main__':floor()

