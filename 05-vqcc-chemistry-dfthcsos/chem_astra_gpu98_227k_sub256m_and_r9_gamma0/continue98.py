# SPDX-License-Identifier: Apache-2.0
"""Launch only child CPU solvers, with one BLAS thread per independent trial."""
from queue96 import *
def main():
    name,n=sys.argv[1:3]
    assert 1<=int(n)<=6
    jobs=[]
    for spec in sys.argv[3:]:
        items=spec.split('/')
        a,kind=items[:2]
        if kind=='deep':args=['deep96.py',a,a+'deep']
        elif kind=='fit':args=['jointfit96.py','arms/'+a+'/'+(items[3] if len(items)>3 else 'coupled0')+'.npz',a+'fit',items[2]]
        elif kind=='tune':args=['lambda96.py','arms/'+a+'/result.npz']
        elif kind=='steady':args=['steady98.py',a,*items[2:]]
        elif kind=='last':args=['leader96.py',a]
        else:raise ValueError(spec)
        jobs.append((name+'_'+a+'_'+kind,args))
    with (D/(name+'.plan.json')).open('x') as f:json.dump(dict(workers=int(n),jobs=jobs),f,indent=2)
    queue(jobs,int(n))
if __name__=='__main__':main()
