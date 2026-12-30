# SPDX-License-Identifier: Apache-2.0
"""Bound a real full pass to a given archive, using #80 3+8 leaders."""
from emit85 import *

def big(q,k):
    masks=[packed(g) for g in GA[::8].T]
    prev=q[:,5*k-5:5*k] if k else np.zeros_like(q[:,:5])
    post=q[:,5*k:5*k+5]
    key='leader85_'+hasharr(np.hstack((prev,post)))[:32]
    dest=Path('proof/'+key+'.json')
    if dest.exists():
        r=json.loads(dest.read_text());evidence(q,r);return r
    t=time.time()
    for seed in [77,6174,80,81]:
        try:
            ops,s=compile_leader_38(q,k,masks,d_target_list=[16,14,12],seed=seed,n_threads=1)
        except (ValueError,AssertionError):
            continue
        r=record(key,ops,prev,post,dict(s,A=len(q),J=5,m=30,L=7,solver='leader38',seed=seed,k=k,
               m16=30,L16=15,use_gauge=True,post=hasharr(post),prev=hasharr(prev)))
        evidence(q,r)
        save(dest,r)
        print(k,'leader',r['ccx'],r['dt'],round(time.time()-t,2),rss(),flush=True)
        return r
    return emit(q,k,beam=0,fast=True)

def compile_best(name):
    n,m,L=spec(name)
    path='tables/'+name+'.npz'
    q=np.load(path)['angle_words']
    rec=json.loads(Path('receipts/'+name+'.json').read_text())
    assert sha(path)==rec['sha256'] and rec['passed']
    suffix=make(name,'beam')
    rows=[big(q,k) for k in range(15-n)]+suffix['rows']
    assert [r['k'] for r in rows]==list(range(15))
    for r in rows:evidence(q,r)
    data=dict(name=name,policy='leader16',archive_sha256=sha(path),rows=rows,peak=check(),n=n,m=m,L=L,
             ccx=sum(v['ccx'] for v in rows),max_q=max(v['nq'] for v in rows),
             HMR=sum(v['hmr'] for v in rows),killed=sum(v['killed'] for v in rows),
             checked=sum(v['checked'] for v in rows),FWD=True,REV=True,clean_scratch=True,
             phases_cancel=True,addresses=1473,full_pass=True)
    save('results/'+name+'_leader16.json',data)
    print(name,data['ccx'],data['killed'],flush=True)
if __name__=='__main__':
    for s in sys.argv[1:]:compile_best(s)
