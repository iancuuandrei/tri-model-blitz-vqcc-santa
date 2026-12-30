# SPDX-License-Identifier: Apache-2.0
"""Astra 94. Symbolic leader/retained control synthesis, no binary serialization."""
from compile94 import *
import leader,cache89
from orientation import controls,frame
SCHED=json.loads((D/'schedules.json').read_text())['B']
BASE=D.parent/'chem_astra89_certify_v7apex_267m_allgreen/release/submission.npz'
WORDPIN='e2260c4e92c1f3a6a17d0c42bedb13d9bb57d9448caa393a86aaefabdcc82f99'
def source():
    z=dict(np.load(BASE,allow_pickle=False))
    assert hashlib.sha256(z['angle_words'].tobytes()).hexdigest()==WORDPIN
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
def reemit(q,k,row):
    x,y=col.ends(q,k)
    opt=row['opts']
    if row['m']==30:
        return leaderemit(q,k,planes(q,k,opt),opt,row.get('hop'))
    pp=f.joint(x,y,opt)
    return f.assemble(x,y,pp,k,opt[-1],True)
def search():
    q=source()['angle_words'];folder=D/'control';folder.mkdir(exist_ok=True)
    for k in (3,6,9):
        x,y=col.ends(q,k)
        start=time.time()
        op=[77,96,6,18];p=planes(q,k,op)
        for t,(seed,n,startat,lim) in enumerate([(94,12,69,23000000),(189,12,69,23000000),(294,13,70,27000000),(394,12,69,33000000),(494,13,70,30000000),(594,12,69,34000000),(694,12,69,25000000),(794,13,70,30000000)]):
            opt=op+[seed,n,2,startat,lim,36,24]
            try:
                ops,st=leaderemit(q,k,p,opt)
                assert sym85.verify_trace(ops,x,y)['ccx']==st['ccx']
                row=dict(k=k,m=30,opts=opt,hop=st['locks'],ccx=st['ccx'],stalls=st['stalls'])
            except (ValueError,AssertionError) as err:row=dict(k=k,opts=opt,failed=str(err))
            row.update(peak_host_bytes=peak_rss(),seconds=time.time()-start)
            print(k,t,row.get('ccx'),row['seconds'],row.get('stalls'),flush=True)
            with (folder/'search.jsonl').open('a') as out: print(json.dumps(row),file=out)
            if row.get('ccx',999)<=271:
                dump(folder/f'new{k}.json',row)
                break
if __name__=='__main__':search()

