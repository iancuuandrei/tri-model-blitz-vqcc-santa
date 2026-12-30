# SPDX-License-Identifier: Apache-2.0
"""Second cache seed on the priority leader positions and a fallback plane seed for B7."""
from tune95 import *
from verify95 import read,validate
d=D/'runs/R3_suffix3/patchall'
folder=d/'retry'
def search(k):
    q=np.load(d/'initial.npz')['angle_words']
    x,y=col.ends(q,k)
    t0=time.time()
    try:
        front=[77,96,6,18] if k!=7 else [177,96,4,18]
        p=planes(q,k,front)
        opt=front+[189,12,2,69,23000000,36,24]
        ops,st=leaderemit(q,k,p,opt)
        z=verify(ops,x,y,folder/f'B{k:02d}.json.gz')
        assert z['ccx']==st['ccx']
        z.update(k=k,m=30,fb=0,opts=opt,split='38',W=st['W'],hi=st['hi'],low=st['lo'],hop=st['locks'])
    except (ValueError,AssertionError,StopIteration) as exc:z=dict(k=k,error=repr(exc))
    z.update(seconds=time.time()-t0,peak_host_bytes=peak_rss())
    dump(folder/f'B{k:02d}.json',z)
    print(k,z.get('ccx'),z.get('error'),z['seconds'],peak_rss(),flush=True)
def finalize():
    old=read(d/'long/proof.json');rows=old['rows'];summary=[]
    for k in (3,7,9):
        x=read(folder/f'B{k:02d}.json')
        summary.append([k,rows[k]['ccx'],x.get('ccx')])
        if x.get('ccx',1000)<rows[k]['ccx']:rows[k]=x
    q=np.load(d/'initial.npz')['angle_words']
    out=total(rows,q)
    out.update(walk=6439+2*out['ccx'],long_trials=old['long_trials'],retry_trials=summary,original_ccx=old['original_ccx'],patch=old['patch'],widths=old['widths'],plant=old['plant'])
    validate(q,out)
    dump(folder/'proof.json',out)
    print(summary,old['ccx'],out['ccx'])
if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    if len(sys.argv)>1:
        if sys.argv[1]=='merge':finalize()
        else:search(int(sys.argv[1]))
    else:
        folder.mkdir(exist_ok=True)
        def run(k):
            subprocess.run([sys.executable,'-u','-B',__file__,str(k)],check=True,creationflags=subprocess.CREATE_NO_WINDOW)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(run,[3,9,7]))
