# SPDX-License-Identifier: Apache-2.0
"""A/B cache-anchor placements on zero-loader input. Symbolic traces only."""
from leader94 import *
def main():
    q=source()['angle_words'];k=0
    x,y=col.ends(q,k)
    folder=D/'control/late';folder.mkdir(exist_ok=True)
    opt=[77,96,6,18]
    p=planes(q,k,opt)
    tr=[]
    for seed,n,anc,start,lim,pool,cut in [(196,12,8,69,25000000,27,17),(294,11,8,69,32500000,27,17),(374,12,8,68,47500000,27,17),(492,12,7,69,23000000,27,18),(494,13,7,68,50000000,27,18)]:
        opts=opt+[seed,n,anc,start,lim,pool,cut];t=time.time()
        try:
            ops,st=leaderemit(q,k,p,opts)
            assert sym85.verify_trace(ops,x,y)['ccx']==st['ccx']
            row=dict(k=0,m=30,ccx=st['ccx'],opts=opts,hop=st['locks'],stats=st)
            print('cost',st['ccx'],st['stalls'],st['n_term'],peak_rss(),flush=True)
        except (ValueError,AssertionError) as err:
            import traceback
            row=dict(k=0,opts=opts,error=traceback.format_exc())
            print(row['error'][-200:],flush=True)
        row.update(peak_host_bytes=peak_rss(),seconds=time.time()-t)
        tr.append(row);dump(folder/'trials.json',tr)
        if row.get('ccx',999)<=277:break
    best=min(tr,key=lambda a:a.get('ccx',999))
    if best.get('ccx',999)<284:
        ops,st=reemit(q,0,best)
        assert st['ccx']==best['ccx']
        v=verify(ops,x,y,folder/'B00.json.gz')
        v.update(k=k,m=30,opts=best['opts'],split='38',W=st['W'],hi=st['hi'],low=st['lo'])
        dump(folder/'row.json',v)
if __name__=='__main__':main()



