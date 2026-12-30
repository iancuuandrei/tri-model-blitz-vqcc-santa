# Astra 98. See adapt98.py and NOTICE for changes.
# SPDX-License-Identifier: Apache-2.0
"""Alternate exact one-row moves and joint W fitting, leaving all two-body words untouched."""
from polish96 import *
from weights94 import free_one
def derive(q,spec):
    for ch in spec:
        if type(ch['mode'])!=int:continue
        P=np.array(ch['P'],'u2')
        first=ch['start'];ref=parity(q[:,first*5:first*5+5],P)
        tags=np.array([parity(q[:,k*5:k*5+5],P)^ref for k in range(first,ch['stop'])]).T
        if 'first_k' in ch:
            tags=tags^tags[:,1:2]
            tags[:,0]&=(1<<ch['first_k'])-1
        ch['tags']=(tags[:,1:] if tags.shape[1]==2 else tags).tolist()
    verify_partition(q,spec)
def sweep(raw,spec,q,w,o,mode):
    y=y_of(decode(q[76:],raw.e),w)
    H=raw.base-unpack(o.ravel()@y)
    orig=q[:76].copy()
    a,old=one(orig,H,raw.e,spec,8)
    stop=spec[0]['start']*5
    trial,_=free_one(H,a,raw.e,stop,10)
    trial=frame(trial,raw.e,OFF[:76])[0]
    assert np.array_equal(a[:,stop:],trial[:,stop:])
    err=np.linalg.norm(matched(H,decode(trial,raw.e))[0])
    if err<old:a=trial
    best,err=one(a,H,raw.e,spec,8)
    q[:76]=best
    verify_partition(q,spec)
    info('sweep',mode,1000*old,1000*err,np.count_nonzero(orig!=best))
    return q,err
def run(path,label):
    checkenv()
    p=path/(label+'.npz')
    d=path/('sweep_'+label);d.mkdir()
    raw=Raw();raw.dual()
    inputs=load()
    q,w,o=loadq(p);raw.e=np.load(p)['tree_edges']
    cfg=json.loads((path/'config.json').read_text())
    spec=cfg['chains']
    derive(q,spec)
    savejson(d/'config.json',cfg)
    records={}
    for i,(alpha,eta,cut) in enumerate(((9.,8e-7,.01968),(15.,5e-7,.01965),(27.,3e-7,.01978),(40.,2e-7,.01987))):
        q,err=sweep(raw,spec,q,w,o,i)
        rec=save_result(raw,d,'s'+str(i),q,w,o,records,inputs)
        if rec['passes']:break
        w,o,st=fit(raw,q,w,o,240,alpha,eta,cut)
        info('fit',st)
        rec=save_result(raw,d,'f'+str(i),q,w,o,records,inputs)
        if rec['passes']:break
    print('done',min(records,key=lambda k:select_key(records[k])),flush=True)
if __name__=='__main__':run(HERE/sys.argv[1],sys.argv[2])

