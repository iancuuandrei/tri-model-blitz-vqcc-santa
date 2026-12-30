# SPDX-License-Identifier: Apache-2.0
from emit import *
from grid156 import make_car5_rows
from verify136 import verify_single_kmb
def dense(A):
    car=make_car5_rows(A)
    rng=np.random.default_rng(A+158)
    def endpoint():
        a=rng.integers(64,size=(A,5),dtype='u1')
        return a|(((a>>5)^car)<<6)
    x,y=endpoint(),endpoint()
    zero=np.zeros_like(x);parts=[];details=[]
    for i,(before,after) in enumerate([(zero,x),(x,y)]):
        key='dense'+str(A)+'_'+str(i)
        raw,rec=compile_one(key,before,after,{})
        parts.append(raw);details.append(rec)
        assert rec['meta']['rank']==30 and rec['meta']['L']==15
    fam=verify_family_64shot(parts,np.hstack([x,y]),salt_prefix='158-dense',repeats=16)
    assert fam['verified'] and fam['observed_mean_one_way_pass']==fam['expected_one_way_pass']
    g.safe_dump_json('proofs/dense'+str(A)+'.json',dict(official=fam,details=details,peak=g.peak_rss_bytes()))
if __name__=='__main__':dense(1219)

