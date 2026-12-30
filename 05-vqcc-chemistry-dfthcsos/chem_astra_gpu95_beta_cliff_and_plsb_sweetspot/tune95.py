# SPDX-License-Identifier: Apache-2.0
"""Apply one long #94 cache schedule per 3+8 leader, then retain cheaper verified traces."""
from proof95 import *
import subprocess,concurrent.futures
def one(d,k):
    folder=d/'long';q=np.load(d/'initial.npz')['angle_words']
    x,y=col.ends(q,k)
    t0=time.time();front=[77,96,6,18]
    try:
        p=planes(q,k,front)
        tail=[374,12,9,68,47500000,27,17] if k==0 else [94,12,2,69,23000000,36,24]
        ops,st=leaderemit(q,k,p,front+tail)
        z=verify(ops,x,y,folder/f'B{k:02d}.json.gz')
        assert z['ccx']==st['ccx']
        z.update(k=k,m=30,fb=0,opts=front+tail,split='38',W=st['W'],hi=st['hi'],low=st['lo'],hop=st['locks'])
    except (ValueError,AssertionError,StopIteration) as exc:
        z=dict(k=k,error=repr(exc))
    z.update(seconds=time.time()-t0,peak_host_bytes=peak_rss())
    dump(folder/f'B{k:02d}.json',z)
    print(k,z.get('ccx'),z.get('error'),z['seconds'],peak_rss(),flush=True)
def main(d):
    folder=d/'long';folder.mkdir(exist_ok=True)
    m=json.loads((d/'config.json').read_text())
    leaders=[i for i,w in enumerate(m['widths']) if not w]
    assert not m['plant']
    def worker(k):
        if not (folder/f'B{k:02d}.json').exists():
            subprocess.run([sys.executable,'-u','-B',__file__,str(d),str(k)],check=True,creationflags=subprocess.CREATE_NO_WINDOW)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(worker,sorted(leaders,key=lambda k:(k%3,k))))
def merge(d):
    data=json.loads((d/'proof/proof.json').read_text());q=np.load(d/'initial.npz')['angle_words']
    rows=[];summary=[]
    for z in data['rows']:
        k=z['k']
        if z['m']==30:
            v=json.loads((d/'long'/f'B{k:02d}.json').read_text())
            summary.append([k,z['ccx'],v.get('ccx')])
            if v.get('ccx',1000)<z['ccx']:z=v
        rows.append(z)
    stats=total(rows,q)
    stats.update(walk=6439+2*stats['ccx'],long_trials=summary,original_ccx=data['ccx'],patch=data['patch'],widths=data['widths'],plant=data['plant'])
    from verify95 import validate
    validate(q,stats)
    dump(d/'long/proof.json',stats)
    print('attempts',summary,'cost',data['ccx'],stats['ccx'],flush=True)
if __name__=='__main__':
    d=Path(sys.argv[1]).resolve();assert d.is_relative_to(D/'runs') and os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    if len(sys.argv)==2:main(d)
    elif sys.argv[2]=='merge':merge(d)
    else:one(d,int(sys.argv[2]))
