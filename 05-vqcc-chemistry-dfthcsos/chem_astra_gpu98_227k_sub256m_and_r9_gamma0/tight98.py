# SPDX-License-Identifier: Apache-2.0
"""Try a wider set of mixed-rank follower schedules and a 95-plane ordinary leader."""
from batch96 import *
def refine(name):
    checkenv()
    folder=D/'arms'/name
    proof=json.loads((folder/'proof.json').read_text())
    p=folder/'result.npz'
    q=np.load(p)['angle_words'];pure(q)
    h=hashlib.sha256(q.tobytes()).hexdigest()
    assert h==proof['word_sha256'] and sha(p)==proof['source_sha256']
    d=folder/'narrow98';d.mkdir(exist_ok=True)
    for row in proof['rows']:
        if row.get('m') in (22,20) and row['ccx']>({20:227,22:237}[row['m']]):
            batch_worker(folder,'strong',row['k'])
    attempts=[]
    for row in proof['rows']:
        if row['m']!=30:continue
        k=row['k'];x,y=col.ends(q,k)
        opts=row.get('opts')
        if not opts:continue
        trial=0
        for seed in [77,173]:
            front=[seed,192,2,20]
            try:
                pre=planes(q,k,front)
                trial+=1
                op,st=leaderemit(q,k,pre,front+opts[4:])
                count=attest(op,x,y)
                assert count==st['ccx']
                attempts.append([k,seed,count])
                if count<row['ccx']:
                    new=dict(verify(op,x,y,d/f'B{k:02d}.json.gz'),k=k,fb=0,m=30,method='narrow38',opts=front+opts[4:],hi=st['hi'],W=st['W'],lo=st['lo'],profile='narrow98',qhash=h,process=cpu_info())
                    savejson(d/f'B{k:02d}.json',new)
                    break
            except (AssertionError,ValueError,TypeError,KeyError,StopIteration,IndexError) as err:
                attempts.append([k,seed,type(err).__name__,str(err)[:80]])
        print('95-plane trials',k,trial,attempts[-1],flush=True)
        savejson(d/'attempts.json',dict(attempts=attempts,process=cpu_info()))
    gather(folder)
if __name__=='__main__':refine(sys.argv[1])
