# SPDX-License-Identifier: Apache-2.0
# At fixed angle words and H1 matching, columns can be scaled by independent
# positive factors while transporting the H2 offsets. Use true error gates.
from receipt92 import *
from scale149 import Copies,store
from scipy.optimize import minimize
import engine144
from fit144 import measure
def run():
    raw,inputs=engine144.context()
    best=(1.e6,None)
    log=[]
    for src in [Path('exports/b8rescue_fit1.npz'),Path('exports/b8rescue_fit2.npz')]+sorted(Path('exports').glob('B8edge*.npz')):
        z=dict(np.load(src))
        model=Copies(raw,z)
        model.goal=3.9148986
        raw.e=z['tree_edges']
        data=np.zeros(2*len(model.o))
        for j,(mu,eps,it) in enumerate([(6e7,2.e-6,270),(9.e8,3e-7,400),(2.e10,4e-8,470),(1.e11,4e-9,420)]):
            res=minimize(lambda a:model.val(a,mu,eps),data,jac=True,method='L-BFGS-B',options=dict(maxiter=it,maxcor=24,maxls=40,ftol=3e-16,gtol=1.e-10))
            data=res.x
            w,o,a=model.val(data,mu,eps,True)
            m=measure(raw,z['angle_words'],w,o)
            rec=dict(src=str(src),j=j,metrics=m,peak=peak_rss())
            log.append(rec)
            print(src,j,m['error_1'],m['error_2'],m['lambda_eff'],peak_rss(),flush=True)
            if exact_pass(m) and m['lambda_eff']<best[0]:
                best=(m['lambda_eff'],rec)
                store(raw,z['angle_words'],w,o,HERE/'exports/B8scale.npz')
        savejson(HERE/'receipts/B8scale.json',dict(best=best,log=log))
if __name__=='__main__':run()




