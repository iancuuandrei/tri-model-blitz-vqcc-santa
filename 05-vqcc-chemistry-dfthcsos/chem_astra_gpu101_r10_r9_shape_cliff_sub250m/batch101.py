# SPDX-License-Identifier: Apache-2.0
"""Astra 101. Serial compilation and independent replay on every physical table."""
from receipt92 import *
from leader101 import fit_leader
from terminal101 import omega,regular
from schedule96 import *
from orientation import pure
from surface96 import derive
from replay101 import replay
import shutil
def compile_packet(folder,q,k,mode,profile):
    x,y=col.ends(q,k)
    path=folder/profile
    path.mkdir(exist_ok=True)
    trace=path/f'B{k:02d}.json.gz'
    log=path/f'B{k:02d}.json'
    if log.exists():
        r=json.loads(log.read_text())
        assert digest(trace)==r['sha256'] and r['qhash']==hashlib.sha256(q.tobytes()).hexdigest()
        return r
    if mode=='omega':ops,st=omega(x,y)
    elif mode in (20,22):ops,st=regular(x,y,mode)
    elif mode is None:ops,st=fit_leader(q,k,profile)
    else:raise ValueError(mode)
    assert all(g[0] in ('X','CX','CCX','HMR','CZ','Z','NEG') for g in ops)
    v=verify(ops,x,y,trace)
    reread=json.loads(gzip.decompress(trace.read_bytes()))
    b=sym87.replay(reread,[sym87.packed(z) for z in x],[sym87.packed(z) for z in y])
    assert b['checked']==v['checked']==len(q)*2 and v['killed']==6 and b['ccx']==v['ccx'] and b['qubits']==v['nq']<=128
    assert b['z_pow']==0 and not any(b['errors'].values())
    row=dict(v,secondary=b,method=st['method'],meta=st,k=k,fb=0,qhash=hashlib.sha256(q.tobytes()).hexdigest(),profile=profile,process=cpu_info())
    savejson(log,row)
    print(folder.name,k,mode,row['ccx'],row['checked'],row['killed'],peak_rss(),flush=True)
    return row
def baseline(tag):
    root=HERE/'runs'/('end'+tag)
    folder=HERE/'arms'/('R'+tag+'_0')
    folder.mkdir(exist_ok=True,parents=True)
    p=root/'base.npz'
    rec=json.loads((root/'base.cpu.json').read_text())
    assert digest(p)==rec['sha256'] and rec['passes']
    target=folder/'result.npz'
    if not target.exists():shutil.copyfile(p,target)
    assert digest(target)==digest(p)
    assert PINS==dict(FCIDUMP=digest(ref.PACKAGED_FCIDUMP),shifts=digest(ref.PACKAGED_FIXED_SHIFTS),checker=digest(dm.__file__),reference=digest(ref.__file__))
    v=table(target,(ref.load_reference(ref.check_fcidump()),ref.load_fixed_shifts()))
    assert v['passes'] and rec['official']==v['official']
    v.update(reference_reparsed=True)
    savejson(folder/'result.cpu.json',v)
    savejson(folder/'config.json',dict(batches={},chains=[],source_run=root.name,source=rec['sha256']))
    print(folder.name,v['official'],flush=True)
def run(name,profile='fast',subset='all'):
    checkenv()
    folder=HERE/'arms'/name
    assert folder.resolve().parent==HERE/'arms'
    p=folder/'result.npz'
    rec=json.loads((folder/'result.cpu.json').read_text())
    assert digest(p)==rec['sha256'] and rec['passes']
    cfg=json.loads((folder/'config.json').read_text())
    with np.load(p,allow_pickle=False) as z:
        q=z['angle_words']
        cost=resource(*z['W'].shape)
    pure(q);derive(q,cfg['chains'])
    assert cost==rec['resources'] and len(q)==cost['A']
    assert cost['Q']==405 and cost['T_nl']=={(10,127,43):6641,(9,127,48):6658,(10,127,41):6465}[tuple(rec['shape'])]
    modes=cfg['batches']
    ks=sorted(range(15),key=lambda k:(str(k) not in modes,k==0,k))
    if subset!='all':ks=[int(i) for i in subset.split(',')]
    if profile!='gather':
        for k in ks:compile_packet(folder,q,k,modes.get(str(k)),profile)
    if subset!='all':return
    rows=[]
    for k in range(15):
        variants=[json.loads(path.read_text()) for path in folder.glob(f'*/B{k:02d}.json')]
        assert variants and all(row['qhash']==hashlib.sha256(q.tobytes()).hexdigest() for row in variants)
        rows.append(min(variants,key=lambda r:r['ccx']))
    out=total(rows,q)
    walk=cost['T_nl']+2*out['ccx']
    out.update(**cost,walk=walk,source_sha256=rec['sha256'],process=cpu_info(),projected_score=walk*cost['Q']*rec['official']['lambda_eff'],score_status='PROJECTED')
    replay(out,p)
    savejson(folder/'proof.json',out)
    print('DOUBLE REPLAY',name,out['ccx'],out['projected_score'],out['checked'],out['killed'],out['max_nq'],flush=True)
if __name__=='__main__':
    checkenv()
    if sys.argv[1]=='baseline':baseline(sys.argv[2])
    else:run(*sys.argv[1:])
