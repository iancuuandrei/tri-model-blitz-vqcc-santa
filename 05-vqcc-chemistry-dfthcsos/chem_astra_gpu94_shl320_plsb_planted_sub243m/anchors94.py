# SPDX-License-Identifier: Apache-2.0
"""Keep additional quadratic anchor functions inside the delayed suffix.
The prefix is replayed with exactly the recorded steering indices."""
from leader94 import *
def main():
    q=source()['angle_words'];k=0
    x,y=col.ends(q,k)
    folder=D/'control/anchors';folder.mkdir(exist_ok=True)
    records=json.loads((D/'control/late/trials.json').read_text())
    old=next(r for r in records if r['opts'][4]==374)
    p=planes(q,k,old['opts'])
    tr=[]
    for n in (9,10):
        opt=old['opts'].copy();opt[6]=n;t=time.time()
        try:
            ops,st=leaderemit(q,k,p,opt,old['hop'])
            assert sym85.verify_trace(ops,x,y)['ccx']==st['ccx']
            row=dict(k=0,m=30,ccx=st['ccx'],opts=opt,hop=st['locks'],stats=st)
            print('cost',st['ccx'],st['stalls'],st['n_term'],peak_rss(),flush=True)
        except (ValueError,AssertionError) as err:
            import traceback
            row=dict(k=0,opts=opt,error=traceback.format_exc());print(row['error'][-200:],flush=True)
        row.update(peak_host_bytes=peak_rss(),seconds=time.time()-t)
        tr.append(row);dump(folder/'trials.json',tr)
        if row.get('ccx',999)<old['ccx']:
            v=verify(ops,x,y,folder/'B00.json.gz')
            v.update(k=k,m=30,opts=opt,split='38',W=st['W'],hi=st['hi'],low=st['lo'])
            dump(folder/'row.json',v)
            break
if __name__=='__main__':main()

