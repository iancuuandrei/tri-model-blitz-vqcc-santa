# SPDX-License-Identifier: Apache-2.0
# #119 also accept inherited pure-high carriers.
"""Legal-domain transition checks independent of search and CUDA pricing."""
from common import *
from table import audit
import handoff
def coefficient(z,k):
    idx=[x for x in range(k+1) if x&k==x]
    rows=np.arange(0,len(z)-k,16)[:,None]+idx
    c=np.bitwise_xor.reduce(z[rows],axis=1)
    return dict(observed_banks=len(c),nonzero_banks=int((c!=0).sum()),nonzero_bits=sum(int(z).bit_count() for z in c),
        distinct=int(len(np.unique(c))),nonzero_mixed_banks=int((c!=c[0]).sum()),first=int(c[0]))
def proof(q):
    assert q.dtype==np.uint8 and q.shape[1]==75 and q.max()<128 and audit(q)['same_lane_carriers'] and audit(q)['pure_columns']==75
    packed=q.reshape(len(q),15,5).astype('i8')@(1<<np.arange(0,35,7,dtype='i8'))
    d=packed.copy()
    d[:,1:]^=packed[:,:-1]
    result=[]
    for j in range(15):
        z=d[:,j]
        info={str(k):coefficient(z,k) for k in (9,11,13)}
        # The three raw masks are zero iff quads (0,1,8,9), (2,3,10,11)
        # and (4,5,12,13) vanish where the corresponding addresses exist.
        checks=[]
        for a in range(0,len(z),16):
            for i in [0,2,4]:
                x=a+i
                if x+9<len(z):checks.append(int(z[x]^z[x+1]^z[x+8]^z[x+9]))
        zero=all(v['nonzero_banks']==0 for v in info.values())
        assert zero==(not any(checks))
        result.append(dict(batch=j,coefficients=info,all_raw_zero=zero,all_mixed_zero=all(v['nonzero_mixed_banks']==0 for v in info.values()),quad_checks=len(checks),quad_failures=sum(bool(x) for x in checks)))
    return result
def main():
    handoff.main()
    path=ROOT/'loader_handoff.json'
    obj=json.loads(path.read_text())
    obj.update(schema_version=2,monomial_rule='Apply a binary subset XOR transform directly to each raw transition in every bank with all required submasks present. Mixed counts report differences from bank 0. No tail padding was scored.')
    for f,item in obj['exports'].items():
        with np.load(ROOT/'exports'/f) as z:q=z['angle_words']
        item['zero_carriers']=int(np.all(q>>6==(q>>5)&1,axis=0).sum())
        item['terminal_masks']=proof(q)
        item['terminal_structural_candidates']=[j for j,s in enumerate(item['terminal_masks']) if s['all_raw_zero'] and item['M16'][j]['rank']<=16]
    save(path,obj)
if __name__=='__main__':main()

