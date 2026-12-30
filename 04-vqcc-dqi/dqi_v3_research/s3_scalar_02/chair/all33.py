# SPDX-License-Identifier: Apache-2.0
"""All admissible rows, no gap filtering. Compare against scalar reference."""
from triple33 import *
def additional():
    data=[]
    for name,i,x in chunks(True):
        if name=='weighted':break
        reason,d,p,_,_=P.run_76_batch(x.T.astype(np.int32))
        idx=[k for k,e in enumerate(reason) if not e]
        if name=='historical':assert len(idx)==14
        else:assert len(idx)==590 and 496 in idx
        data.append(np.vstack([d[:,idx],p[:,idx]]).T.astype(F.Z))
    a=np.vstack(data);b=a.copy()
    b[:,36:]=solve(a.T[:36],a.T[36:],Counter())[0].T
    return a,b
if __name__=='__main__':
    quick='--fast' in sys.argv
    x,y=inputs(quick)
    a,b=additional()
    info=read(HERE/'receipts/chart.json')['VERIFIED']['groups']
    assert all(max(map(int,v['after']))<=3 for v in info.values())
    v=run(np.vstack([x,a]),np.vstack([y,b]),program)
    assert v['total_T']==173904 and v['rows']==len(x)+604 and v['peak_Q']==889
    assert v['forward']['chart']==v['backward']['chart']==860
    v.update(weighted=len(x),historical=14,directed=590,upstream_failures=74,
         original_gap13_included=True,weighted_src_sha=sha(x),weighted_result_sha=sha(y))
    print('VERIFIED all admissible rows',v['rows'],v['sign_lane_pairs'])
    write_result('triple',v,scope='Gated scalar S3 with degree steps 1 to 3, not an arbitrary-gap proof. Count excludes upstream failures.')
