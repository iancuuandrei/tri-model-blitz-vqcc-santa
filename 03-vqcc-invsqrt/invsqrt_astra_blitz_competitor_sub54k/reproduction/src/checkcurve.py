# SPDX-License-Identifier: Apache-2.0
from opt import *
from curve import *
import json
def run():
    work=ROOT.parent/'work'
    a=np.load(work/'front5.npz')
    q,p,k=[a[i] for i in ('q','p','k')]
    t=np.load(work/'ref.npz')
    tar,tol=t['target'],t['tol']
    c=correction()
    u=2*p+c[(p>>7)+2048]
    y,v=main(q,u)
    print(u.min(),u.max(),y.min(),y.max(),flush=True)
    for nrot in (33,32):
        r=fit(y,k,tar,tol,nrot)
        print(r,flush=True)
        (work/f'angles{nrot}.json').write_text(json.dumps(r,indent=2))
if __name__=='__main__':run()

