# SPDX-License-Identifier: Apache-2.0
from tower import ELEM,COORD
from fixtures import HOME,np,C,sys,save,sha,mul
from tail import power
def run():
    dll=C.CDLL(str(HOME/'tmp'/'cosets.dll'))
    dll.cover.argtypes=[C.c_int,C.c_int]+[C.c_void_p]*4
    sub=set(map(int,ELEM[1:64]))
    assert sub=={power(2,i*65) for i in range(63)}
    rows=[]
    for k in range(1,6):
        rng=np.random.default_rng(7630+k)
        r=1<<k
        assert {power(u,r) for u in sub}==sub
        basis=rng.integers(1,4096,size=(512,k-1),dtype=np.uint16)
        hit=np.zeros((65,4096),np.uint8)
        steps=np.zeros(1,np.int32)
        missing=dll.cover(k,len(basis),*(u.ctypes.data for u in (basis,ELEM,hit,steps)))
        print("r",r,"uncovered",missing,"steps",int(steps[0]),flush=True)
        assert missing>=0 and int(hit.sum())+missing==65*4094
        for i in range(65):assert hit[i,0]==hit[i,power(2,i)]==0
        rows.append(dict(r=r,coordinate=35-r,normalized_pairs=int(hit.sum()),missing=missing,steps=int(steps[0]),certificate_sha=sha(hit)))
    return rows
if __name__=="__main__":run()
