# Colab V8 adaptation, Apache-2.0
# SPDX-License-Identifier: Apache-2.0
# Modified by Astra 96. Extracted math and symbolic functions. See NOTICE.
from working_set import limit_rss,peak_rss
limit_rss()
import sys,os,gzip,json,hashlib,time,itertools
from pathlib import Path
import numpy as np
import groups94 as f,columns93 as col,sym85,sym87
import leader,cache89
from orientation import controls,frame
D=Path(__file__).parent.resolve()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def verify(ops,x,y,path):
    path=Path(path);path.parent.mkdir(exist_ok=True,parents=True)
    bs=json.dumps(ops,default=lambda v:v.item(),separators=(',',':')).encode()
    path.write_bytes(gzip.compress(bs,compresslevel=5,mtime=0))
    reread=json.loads(gzip.decompress(path.read_bytes()))
    z=sym85.verify_trace(reread,x,y)
    zz=sym87.replay(reread,[sym87.packed(row) for row in x],[sym87.packed(row) for row in y])
    assert z['ccx']==zz['ccx'] and z['nq']==zz['qubits']<=128
    assert z['killed']==z['mutations']==6 and z['checked']==2*len(x) and not any(g[0].startswith('Z_POW') for g in reread)
    z.update(trace=str(path.relative_to(D).as_posix()),sha256=sha(path),phase_all_outcomes=True,hmr_residual=0,z_pow=0)
    return z
def planes(q,k,opts):
    seed,beam,rep,dt=opts[:4]
    x,y=col.ends(q,k)
    return leader.solve_m8_paired_planes(col.dbits(x^y),[],[dt],seed+7919*k,1,beam,rep)
def leaderemit(q,k,p,opt,hop=None):
    if len(opt)==8:
        seed,n,anc,slack=opt[4:]
        return leader.compile_leader_38(q,k,controls(len(q)),sched_seed=seed,n_threads=1,n_pref_lock=n,n_keep_anc_override=anc,lock_slack=slack,pairs_cached=p,verify=False)
    seed,n,anc,start,lim,pool,cut=opt[4:]
    return cache89.compile_leader_38(q,k,controls(len(q)),sched_seed=seed,n_threads=1,n_pref_lock=n,n_keep_anc_override=anc,prefix_start=start,budget=lim,pairs_cached=p,verify=False,pool=pool,cut=cut,hop=hop)
def total(rows,q):
    assert [z['k'] for z in rows]==list(range(15))
    stats=dict(rows=rows,word_sha256=hashlib.sha256(q.tobytes()).hexdigest(),phase_all_outcomes=True,hmr_residual=0,z_pow=0,
        max_nq=max(z['nq'] for z in rows),peak_host_bytes=peak_rss(),status_tag='VERIFIED')
    for key in ('ccx','checked','killed','mutations','hmr','gates'):stats[key]=sum(z[key] for z in rows)
    assert stats['killed']==stats['mutations']==90 and stats['checked']==30*len(q) and stats['max_nq']<=128
    return stats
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
