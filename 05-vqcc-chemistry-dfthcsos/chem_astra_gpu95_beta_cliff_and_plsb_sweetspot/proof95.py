# SPDX-License-Identifier: Apache-2.0
"""Full symbolic proof on physical words with local leader and follower optimization."""
from compile95 import *
from lattice95 import Flexible
def emit_leader(q,k,path,optimize):
    x,y=col.ends(q,k)
    attempts=[]
    fronts=([77,96,6,18],[177,96,4,18],[77,128,8,16]) if optimize else ([77,8,1,18],[77,6,1,16],[77,16,2,16])
    for front in fronts:
        try:p=planes(q,k,front);break
        except (ValueError,AssertionError):continue
    else:raise ValueError('no paired leader')
    best=None
    search=([[94,12,2,69,23000000,36,24],[189,12,2,69,23000000,36,24],[294,13,2,70,27000000,36,24],
        [394,12,2,69,33000000,36,24],[494,13,2,69,30000000,36,24],[594,12,2,69,34000000,36,24],
        [694,12,2,69,25000000,36,24],[794,13,2,70,30000000,36,24],[77,13,2,16]] if k else
        [[374,12,9,68,47500000,27,17],[196,12,8,69,25000000,27,17],[294,11,8,69,32500000,27,17],
         [374,12,8,68,47500000,27,17],[492,12,7,69,23000000,27,18],[494,13,7,68,50000000,27,18],[377,13,8,21],[77,13,8,16]])
    for tail in search:
        if not optimize and tail not in ([77,13,2,16],[377,13,8,21],[77,13,8,16]):continue
        opt=front+tail
        try:
            ops,st=leaderemit(q,k,p,opt)
            assert sym85.verify_trace(ops,x,y)['ccx']==st['ccx']
        except (ValueError,AssertionError,StopIteration) as exc:
            attempts.append([opt,repr(exc)]);continue
        attempts.append([opt,st['ccx']])
        if not best or st['ccx']<best[1]['ccx']:best=ops,st,opt
        if not optimize or st['ccx']<=(271 if k else 282):break
    if not best and not optimize:return emit_leader(q,k,path,True)
    assert best,attempts
    ops,st,opt=best
    z=verify(ops,x,y,path)
    assert z['ccx']==st['ccx']
    z.update(k=k,m=30,fb=0,opts=opt,attempts=attempts,split='38',W=st['W'],hi=st['hi'],low=st['lo'])
    return z
def improve(q,k,path,z,m):
    r=m['widths'][k]
    if r not in (8,10) or z['fb'] or k==0:return z
    x,y=col.ends(q,k);X,idx,fan=f.coeffs(x,y)
    assert len(idx)==30-r
    choices=[]
    for a in range(10):
        try:
            l=f.front(X,fan,1,89+a)
            tail=f.group(X,f.G555[2],fan,12 if r==8 else 8,891+a)
            checks=rref(m['checks'][:r]) if m['plant'] else []
            if not checks:tail['late']=min(range(5),key=lambda j:sum((p[1]|p[2])>>j&1 for p in tail['pairs']))
            ops,st=f.assemble(x,y,l+[tail],k,84+a,True,checks)
            assert sym85.verify_trace(ops,x,y)['ccx']==st['ccx']
        except (ValueError,AssertionError,StopIteration):continue
        choices.append([a,st['ccx']])
        if st['ccx']<z['ccx']:
            v=verify(ops,x,y,path)
            assert v['ccx']==st['ccx']
            z=dict(v,k=k,r=r,m=len(idx),planted=m['plant'],fb=0,checks=rref(m['checks'][:r]),split='joined555',attempt=a,
                   W=st['W'],hi=st['hi'],low=st['lo'])
        if st['ccx']<=({8:237,10:228}[r]-int(m['plant'])*r):break
    z['join_trials']=choices
    return z
def prove(path,optimize=False):
    path=Path(path).resolve()
    assert path.is_relative_to(D/'runs') and os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    cfg=json.loads((path.parent/'config.json').read_text())
    rc=json.loads(path.with_suffix('.cpu.json').read_text())
    assert sha(path)==rc['sha256']
    with np.load(path,allow_pickle=False) as t:q=t['angle_words']
    lock=Flexible(cfg['widths'],cfg['plant'],cfg['checks'],cfg['patch']);lock.check(q)
    folder=path.parent/('proof' if path.stem=='initial' else path.stem+'.proof');folder.mkdir(exist_ok=True)
    rows=[]
    for k in range(15):
        target=folder/f'B{k:02d}.json.gz'
        r=cfg['widths'][k]
        zero=(not k and cfg['plant'] and cfg['widths'][1])
        if r or zero:
            ix=k or 1
            fb=2 if ix in cfg['patch'] else 0
            c=cfg['checks'][:cfg['widths'][ix]]
            z=emit(*col.ends(q,k),c,cfg['plant'],fb,k,target,fast=not optimize)
            if optimize:z=improve(q,k,target,z,cfg)
        else:z=emit_leader(q,k,target,optimize)
        rows.append(z)
        print(k,z['ccx'],z['nq'],z['killed'],peak_rss(),flush=True)
    stats=total(rows,q)
    stats.update(walk=6439+2*stats['ccx'],optimize=optimize,patch=cfg['patch'],widths=cfg['widths'],plant=cfg['plant'])
    dump(folder/'proof.json',stats)
    print('full',path.name,stats['ccx'],stats['checked'],stats['killed'],stats['max_nq'],flush=True)
if __name__=='__main__':
    if sys.argv[1]=='pilot':
        # Independently randomize payload between each column, retain the legal gauge.
        q,_=fixture95(8,False,2)
        # A true leader has independent payloads between the paired columns.
        v=np.random.default_rng(95419).integers(0,64,(1473,5),dtype="u1")
        q[:,5:10]=v^((v&32)<<1)^planted_shift(1473)[:,5:10]
        for k in ([1] if (D/"synthetic"/"leader0.json").exists() else [0,1]):
            z=emit_leader(q,k,D/'synthetic'/f'leader{k}.json.gz',True)
            print(k,z['ccx'],z['nq'],z['checked'],z['killed'],flush=True)
            dump(D/'synthetic'/f'leader{k}.json',z)
    else:prove(sys.argv[1],'--optimize' in sys.argv)
