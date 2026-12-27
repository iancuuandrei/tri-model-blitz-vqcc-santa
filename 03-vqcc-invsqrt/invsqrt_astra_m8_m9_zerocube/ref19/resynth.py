# SPDX-License-Identifier: Apache-2.0
"""Derive the Boolean care sets independently of the frozen product DAGs.

The default replays the distributed polynomial coefficients directly.
With --search, solve the given functions afresh at the same product count.
"""
import argparse,json
from program import program
from vendor.invsqrt_fk_minand_sb import encode,extract,evaluate,Solver
from core import ROOT,np

def care():
    names=['w23','w24','w22','q18','q19','q20']
    # At t=11 the last decision used is taken before the t=11 update.
    # Previous updates are multiples of 4096. Enumerating all such bins,
    # including both extreme bins, covers the complete interval.
    v=np.repeat(np.arange(128,dtype=np.int64),256)
    u=np.tile(np.arange(-128,128,dtype=np.int64)*4096,128)
    d=257+2*v
    use=(u<=(1<<27)//(d-1)+16)&(u+4095>=-(1<<27)//(d+1)-16)
    v,d,u=v[use],d[use],u[use]
    bits={f'q{15+i}':v>>i&1 for i in range(7)}
    V=(1<<27)+u
    for t in range(18,10,-1):
        a=(V<0).astype(np.int64)
        bits[f'w{t+9}']=1-a
        V-=(1-2*a)*(d<<t)
    for name in names:
        p=program(name)
        raw=np.unique(np.stack([bits[z] for z in p['inputs']+[name]],axis=1),axis=0)
        table={tuple(map(int,t[:-1])):(int(t[-1]),) for t in raw}
        assert len(table)==len(raw),name
        yield name,p,table

def replay(name,p,table,search):
    n=len(p['inputs']);size=len(p['gates'])
    clauses,coeff=encode(table,n,1,size)
    # Older DAGs may use a different XOR basis from the symmetry-broken
    # encoding. Verify their functional witnesses directly before a fresh fit.
    assert all(evaluate(p,n,x)==v for x,v in table.items()),name
    if search:
        with Solver(name='cadical195',bootstrap_with=clauses) as so:
            assert so.solve(),name
            opt=extract(set(x for x in so.get_model() if x>0),coeff,n,1,size)
            assert all(evaluate(opt,n,x)==v for x,v in table.items())
            opt['inputs']=p['inputs']
            (ROOT/'tmp').mkdir(exist_ok=True)
            (ROOT/'tmp'/f'{name}.json').write_text(json.dumps(opt,indent=2))
    print(name,len(table),'patterns',size,'products',flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--search',nargs='*',default=[])
    args=a.parse_args()
    for name,p,table in care():
        replay(name,p,table,name in args.search)
