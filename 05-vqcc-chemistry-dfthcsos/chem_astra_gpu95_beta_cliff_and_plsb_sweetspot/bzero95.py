# SPDX-License-Identifier: Apache-2.0
"""Search a second 5+5+5 decomposition for the zero-input compressed leader."""
from compile95 import *
def tryzero(path):
    path=Path(path).resolve()
    assert path.is_relative_to(D)
    if path.suffix=='.npy':q=np.load(path)
    else:q=np.load(path)['angle_words']
    folder=path.parent/'B0_alternate';folder.mkdir(exist_ok=True)
    x,y=col.ends(q,0)
    X,idx,fan=f.coeffs(x,y);m=len(idx)
    assert 20<=m<=24
    best=None;trials=[]
    for seed in range(95,99):
        for split in ['555','87']:
            gs=f.search(x,y,f.G555 if split=='555' else f.G87,seed,8,2)
            for s in range(seed,seed+3):
                try:
                    ops,st=lp.assemble(x,y,gs,0,s,False)
                    assert st['free_high']==8 and not st['checks']
                    assert sym85.verify_trace(ops,x,y)['ccx']==st['ccx']
                except (ValueError,AssertionError,StopIteration):continue
                trials.append([split,seed,s,st['W'],st['hi'],st['ccx']])
                if best is None or (st['ccx'],len(ops))<(best[1]['ccx'],len(best[0])):best=ops,st,split,seed
    assert best
    ops,st,split,seed=best
    z=verify(ops,x,y,folder/'B00.json.gz')
    z.update(k=0,m=m,split=split,W=st['W'],hi=st['hi'],lo=st['lo'],seed=st['seed'],plane_seed=seed,free_high=8,trials=trials,stages=st['stages'])
    dump(folder/'leader.json',z)
    proof=json.loads((path.parent/('proof.json' if path.suffix=='.npy' else 'proof/proof.json')).read_text())
    assert proof['word_sha256']==hashlib.sha256(q.tobytes()).hexdigest()
    stats=total([z]+proof['rows'][1:],q)
    stats['walk']=6439+2*stats['ccx']
    dump(folder/'proof.json',stats)
    print(path.parent.parent.name,path.parent.name,proof['rows'][0]['ccx'],z['ccx'],split,proof['ccx'],stats['ccx'],flush=True)
if __name__=='__main__':
    for p in sys.argv[1:]:tryzero(p)
