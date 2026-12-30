# Colab V8 adaptation, Apache-2.0
# SPDX-License-Identifier: Apache-2.0
"""Try the terminal functional on every noninitial ordinary leader of the top fixed grid."""
from proof96 import *
from queue96 import queue
def job(arm,k):
    checkenv()
    folder=D/'arms'/arm
    prior=json.loads((folder/'proof.json').read_text())
    row=prior['rows'][k]
    assert k>0 and row['m']==30
    q=np.load(folder/'result.npz')['angle_words'];pure(q)
    assert hashlib.sha256(q.tobytes()).hexdigest()==row['qhash']
    c.aw=q
    path=folder/'terminal96'
    path.mkdir(exist_ok=True)
    file=path/f'B{k:02d}.json'
    if file.exists():return
    x,y=col.ends(q,k)
    raw=col.dbits(x^y)
    front=row.get('opts',row.get('front'))[:4]
    p=planes(q,k,front)
    base=c.highbase(3,{17+i*7:v for i,v in enumerate(controls(len(q)))},184)
    low=row['ccx'];tests=[]
    for n,pose,seed in [(11,609,1115),(12,626,1132)]:
        try:
            ordered=c.order_pairs(p[0],len(base),[c.projected(v,184) for v in base.values()],n,pose)
            ev,stats=c.b1cache(ordered,base,raw,k,seed,92,n)
            ops,info=c.emit38(k,raw,base,ev,stats)
            cost=attest(ops,x,y)
        except (AssertionError,ValueError,KeyError,StopIteration,IndexError,TypeError) as ex:
            tests.append([n,pose,seed,type(ex).__name__,str(ex)[:100]])
            continue
        tests.append([n,pose,seed,cost])
        if cost<low:
            new=dict(verify(ops,x,y,path/f'B{k:02d}.json.gz'),k=k,fb=0,m=30,method='terminal_38',front=front,n=n,pose=pose,seed=seed,
                     T=info['tail_functional'],high=info['high'],profile='terminal96',qhash=row['qhash'],process=cpu_info())
            low=cost
            savejson(file,new)
        if cost<=270:break
    print(k,row['ccx'],low,tests,peak_rss())
    savejson(path/f'trial_{k:02d}.json',dict(k=k,prior=row['ccx'],best=low,attempts=tests,process=cpu_info()))
if __name__=='__main__':
    checkenv()
    arm=sys.argv[1]
    if len(sys.argv)>2:job(arm,int(sys.argv[2]))
    else:
        pre=json.loads((D/'arms'/arm/'proof.json').read_text())
        items=[r['k'] for r in pre['rows'] if r['k'] and r['m']==30 and r['ccx']>270]
        queue([(arm+'_final_leader_'+str(k),['leader96.py',arm,k]) for k in reversed(items)],4)
        print('Improved traces',len(list((D/'arms'/arm/'terminal96').glob('B*.json'))))
