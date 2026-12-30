# SPDX-License-Identifier: Apache-2.0
"""Focused #96 high-address schedule on the actual winning words. One steering thread per trial."""
from batch96 import *
from queue96 import queue
def job(name,k):
    folder=D/'arms'/name
    p=folder/'result.npz'
    q=np.load(p)['angle_words'];pure(q)
    pop=json.loads((folder/'proof.json').read_text())
    row=pop['rows'][k]
    assert pop['source_sha256']==sha(p) and row['qhash']==hashlib.sha256(q.tobytes()).hexdigest()
    prior=row['ccx'];base=prior
    d=folder/'focus394';d.mkdir(exist_ok=True)
    front=row['opts'][:4]
    x,y=col.ends(q,k)
    pre=planes(q,k,front);record=[]
    for seed in [394]:
        opt=front+[seed,12,2,69,33000000,36,24]
        try:
            op,st=leaderemit(q,k,pre,opt)
            n=attest(op,x,y)
            assert n==st['ccx']
        except (AssertionError,ValueError,KeyError,StopIteration,TypeError,IndexError) as err:
            record.append([seed,type(err).__name__,str(err)[:80]])
            continue
        record.append([seed,n])
        if n<prior:
            new=dict(verify(op,x,y,d/f'B{k:02d}.json.gz'),k=k,fb=0,m=30,method='leader38',opts=opt,hi=st['hi'],W=st['W'],lo=st['lo'],profile='focus394',qhash=row['qhash'],process=cpu_info())
            savejson(d/f'B{k:02d}.json',new)
            prior=n
    savejson(d/f'trial_{k:02d}.json',dict(k=k,prior=base,best=prior,attempts=record,process=cpu_info()))
    print(k,base,prior,record)
if __name__=='__main__':
    checkenv()
    arm=sys.argv[1]
    if len(sys.argv)>3:job(arm,int(sys.argv[3]))
    else:
        folder=D/'arms'/arm
        prior=json.loads((folder/'proof.json').read_text())
        items=[r['k'] for r in prior['rows'] if r['k'] and r['m']==30 and r['ccx']>271 and r.get('opts')]
        queue([(arm+'_394_'+str(k),['lead394_98.py',arm,'single',k]) for k in sorted(items,key=lambda t:(t not in (9,11),t))],int(sys.argv[2]))
        gather(folder)

