# SPDX-License-Identifier: Apache-2.0
"""Try the #96 leading-packet schedule once, retaining only an improved replayed trace."""
from batch96 import *
checkenv()
folder=D/'arms'/sys.argv[1]
p=folder/'result.npz'
q=np.load(p)['angle_words'];pure(q)
pop=json.loads((folder/'proof.json').read_text())
row=pop['rows'][0]
assert pop['source_sha256']==sha(p) and row['qhash']==hashlib.sha256(q.tobytes()).hexdigest()
dest=folder/'initial98';dest.mkdir()
opt=[77,96,6,18,374,12,9,68,33500000,27,17]
x,y=col.ends(q,0)
rec=dict(original=row['ccx'],options=opt)
try:
    front=planes(q,0,opt[:4])
    ops,st=leaderemit(q,0,front,opt)
    n=attest(ops,x,y)
    assert n==st['ccx']
    rec['attempt']=n
    if n<row['ccx']:
        new=dict(verify(ops,x,y,dest/'B00.json.gz'),k=0,fb=0,m=30,method='leader38',opts=opt,hi=st['hi'],W=st['W'],lo=st['lo'],profile='initial98',qhash=row['qhash'],process=cpu_info())
        savejson(dest/'B00.json',new)
except (AssertionError,ValueError,KeyError,StopIteration,TypeError,IndexError) as err:
    rec.update(failure=type(err).__name__,reason=str(err)[:120])
rec['process']=cpu_info()
savejson(dest/'trial.json',rec)
print(rec,flush=True)
