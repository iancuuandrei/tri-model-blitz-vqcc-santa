# SPDX-License-Identifier: Apache-2.0
"""Lift the optimized bank labels into full-rank synthetic endpoints."""
from compile94 import *
def main():
    out=[]
    for row in json.loads((D/'bank_optima.json').read_text())['rows']:
        r=row['r'];checks=row['checks'];n=len(row['bank_ids'])
        assert n==93
        rng=np.random.default_rng(9456+r)
        units=np.array([col.unpack(m,30) for _,m in checks])
        s=((np.array(row['bank_ids'])[:,None]>>np.arange(r))&1).astype('u1')
        def endpoint():
            v=rng.integers(0,2,(1473,30),dtype='u1')
            v[:,[j for j,_ in checks]]^=(v@units.T&1)^s[np.arange(len(v))>>4]
            q=v.reshape(-1,5,6)@(1<<np.arange(6,dtype='u1'))
            return q^((q&32)<<1)^planted_shift(1473)[:,:5]
        x=endpoint();y=endpoint()
        dest=D/'synthetic'/f"optimal_{r}_{row['head']}.json.gz"
        a=compile_case(x,y,30-r,True,checks,'555' if r==10 else '87',1,dest)
        assert [col.pack(t) for t in s.T]==a['controls']['bank_columns']
        a.update(head=row['head'],followers=row['followers'])
        out.append(a)
        print(r,row['head'],a['ccx'],a['nq'],a['controls']['high_rank92'],flush=True)
    dump(D/'bank_proofs.json',dict(rows=out,peak_host_bytes=peak_rss()))
if __name__=='__main__':main()

