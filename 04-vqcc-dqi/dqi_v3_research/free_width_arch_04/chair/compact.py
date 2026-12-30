# SPDX-License-Identifier: Apache-2.0
"""Keep the nominal tree and change only the masked reciprocal primitive.
Code and files of the Astra proposal are never edited."""
from local4 import *
import nine
import mask3
def main():
    old=rec4('nine')['VERIFIED']
    z=nine.live(18);active,states=nine.frames(z,fixture(18)[:,0])
    assert sha(active.astype('<u4'))==old['indices_hash']
    pa=nine.pa
    table={}
    prior=pa.rcpt,pa.unrcpt
    # The in-process replacement never touches any archived file.
    try:
        pa.rcpt,pa.unrcpt=mask3.make,mask3.clear
        for a,b in zip(nine.stops,nine.stops[1:]):
            r=nine.test(a,b,z,active,states,True)
            ref=old['segments'][str(a)]
            for k in ('rows','active','x_sha','y_sha'):assert r[k]==ref[k]
            table[str(a)]=r
    finally:
        pa.rcpt,pa.unrcpt=prior
    f,r=[sum(sum(x[i].values()) for x in table.values()) for i in ('leaf_forward','leaf_return')]
    assert (f,r)==(30672,30756)
    total=f+r+6084
    limits=[]
    for b in (300,295,290):
        t=budget3(889,b)-total
        limits.append(dict(goal=b,remaining_T=t,beyond_triangles_T=t-7752,
                           M_each_if_otherwise_free=math.ceil((t-7752)/84)-1))
    vals=sum(s['sign_lane_pairs'] for s in table.values())
    print('VERIFIED',f,r,vals,'PROJECTED',total,limits,flush=True)
    done4('compact',dict(segments=table,iso_setup_return_T=8*108,forward_T=f,return_T=r,
          local_rows_delta=-192,all_signs=vals,scope='Same segments and active cases as nine. 8 input and release pairs excluded in the continuous model.'),
        dict(fixed_T=total,grant_T=21200,limits=limits,score_with_grants=whole3(total+21200),
           scope='Long nodes, controls, other paths, S3 compatibility, and cost of retaining the reciprocal across joins incomplete.',
           net_saving=None,new_score=None,build=False))
if __name__=='__main__':main()
