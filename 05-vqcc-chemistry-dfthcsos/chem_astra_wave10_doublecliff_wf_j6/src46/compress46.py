# SPDX-License-Identifier: Apache-2.0
"""A complete rank-46 path from the self-generated 48-copy chart."""
from pathlib import Path
import numpy as np
from compile import Writer,hashfile,archive
from dictionary import plan
import bank,shutil,json,sys
from rank import deltas
import prove

def alternative(H,ns,b,low,terms,seed):
    # The second trial starts with 50 high directions and aligns the next
    # 40 factors at once. All bank expressions are freshly synthesized.
    old=bank.prefix
    def prefix(free,H,targets,rng):
        W,ev,quad=bank.seed_space(free,H,50,rng)
        desired=targets[:40];attempts=0
        S=bank.span(W+desired)
        while len(W)<len(S):
            hit=bank.steer(H,W,desired,rng,1400000)
            if hit is None:raise ValueError(('prefix steering failed',len(W)))
            x,y,c=hit;attempts+=c
            ev.append((x,y));W.append(x&y)
        assert all(bank.solve(bank.span(W),x) is not None for x in desired)
        return ev,quad,40,attempts
    try:
        bank.prefix=prefix
        return bank.build(H,ns,b,low,terms,seed)
    finally:bank.prefix=old

def emit():
    out=Path('strict46');out.mkdir(exist_ok=True)
    old=Path('h3strict')
    oracle=Path('h3a-v46-measured.npz')
    q=np.load(oracle,allow_pickle=False)
    reference=np.load(old/'submission.npz',allow_pickle=False)
    for k in ('angle_words','tree_edges','brot','U'):assert np.array_equal(q[k],reference[k])
    assert q['W'].shape==(9,129,46)
    shutil.copyfile(oracle,out/'submission.npz')
    baseplan=json.loads(Path('h3strict.compile.json').read_text())
    rows=[]
    for k,d in enumerate(deltas(q['angle_words'])):
        prev=baseplan['loaders'][k]
        member=f'angle_k_{k}.kmb'
        assert hashfile(old/member)==prev['sha256']
        best=prev.copy()
        buf=(old/member).read_bytes()
        new=None
        terms,r,vals=plan(d,8,3,717+k*139)
        try:
            base,events,stats=alternative(155,11,8,3,terms,6411+601*k)
        except ValueError as ex:
            print('no alternate cover',k,ex,flush=True)
        else:
            w=Writer(11,8,3,155)
            other=w.emit(base,events,vals,terms)
            new=w.ccx
            if new<prev['ccx']:
                buf=other
                best.update(ccx=new,hmr=w.meas,ops=len(w.lines),qubits=int.from_bytes(buf[20:24],'little'),**stats)
        (out/member).write_bytes(buf)
        best.update(sha256=hashfile(out/member),alternate_ccx=new,base_ccx=prev['ccx'])
        print('choice',k,prev['ccx'],new,best['ccx'],flush=True)
        rows.append(best)
    ccx=sum(v['ccx'] for v in rows)
    Path('strict46.compile.json').write_text(json.dumps(dict(loaders=rows,ccx=ccx,rank=sum(v['rank'] for v in rows)),indent=2))
    archive('strict46.zip',[(f,f.name) for f in out.iterdir()])
    print('rank 46',ccx,hashfile('strict46.zip'),flush=True)
    prove.run('strict46')
if __name__=='__main__':emit()
