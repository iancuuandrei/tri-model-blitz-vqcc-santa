# SPDX-License-Identifier: Apache-2.0
"""Adapted from R6 chair/end_to_end.py. This test passes only S to the direct CPU map.
The h9-to-phase and inverse gates are the real previously measured circuits.
"""
import common as cur
from tail import Gates,price
from fixtures9 import source9
from tail8 import Eight
from roll import Rolling,Tower
from tower import COORD,ELEM,BASIS
import tower
from tail import matrix_ops,apply
from fixtures import HOME,R5,load,save,cohort,source,sha,pack,unpack,mul,sys,np,psutil,exp,prior,neon,scale,phase,Online16,markers16
from check import weights,vmul
from collections import Counter
import gc,hashlib,time

def join(data,original,bank,target,klass=Gates,depth=10):
    n=len(data)
    expected=pack(data)
    local=pack(original)
    leaves,down=klass(local,n).run(depth,True)
    assert leaves==expected
    word=leaves[:35];val=leaves[35:]
    c=Online16(n)
    for x in word:c.push(x)
    assert c.live==750 and c.marker==markers16(expected[:35],n)
    assert word==[w[:8] for w in expected[:35]]
    forward=Counter(c.ops);c.ops.clear()
    # phase() reads only the marker and the 20 live bits per slot. The literal higher labels
    # are used to verify the marker state and every pointer value, not as controls.
    x=unpack(expected[:35],n)
    g=unpack(val,n)
    call=phase(x,g,bank,target)
    assert call['boundary_Q']==750 and call['peak_Q']==876 and call["T"]==19215
    for w in reversed(word):c.pop(w)
    assert leaves==expected and c.live==840 and not c.marker and not c.raw
    assert forward==c.ops and price(forward)==861 and c.peak==867
    end,up=klass(leaves,n).run(depth,False)
    assert end==local
    both=Counter(down["ops"])+Counter(up["ops"])
    both.update(c.ops);both.update(forward);both.update(call["ops"])
    assert price(both)==down['T']+up['T']+1722+19215
    return unpack(end,n),dict(depth=depth,T=price(both),Q=max(c.peak,down['Q'],up['Q'],call['peak_Q']),packing_boundary=750,packing_both=1722,
        phase_T=19215,down_T=down["T"],up_T=up["T"],HMR_per_shot=both['HMR'],quantum_ops=dict(both),
        down_sha256=down['ledger_sha256'],up_sha256=up['ledger_sha256'],phase_classical_bits=call['classical_bits'])
def transpose_basis(M,ops,reverse=False):
    # The matrix whose rows are BASIS is the transpose of the map from tower coordinates.
    for i,j in (reversed(ops) if reverse else ops):
        u,v=M[i],M[j]
        for k in range(4096):v[k]^=u[k]

def run(klass=Gates,depth=10,name='end_to_end.json',fast=None):
    lib=cur.dll("pencil")
    assert klass is Tower and depth==9
    digestS=hashlib.sha256();digest9=hashlib.sha256()
    if fast is None:fast='--fast' in sys.argv
    aligned=getattr(klass,'aligned',False)
    lookup=COORD[exp] if aligned else exp
    if aligned:
        trans=matrix_ops(lambda v:sum(((c&v).bit_count()%2)<<j for j,c in enumerate(BASIS)))
        for v in range(4096):
            w=apply(v,trans)
            assert all(((v&int(ELEM[1<<i])).bit_count()&1)==((w>>i)&1) for i in range(12))
    rng=np.random.default_rng(prior['seed'])
    p=weights();virtual=np.argsort(lookup);begin=time.monotonic()
    rows=prior["cohorts"] if not fast else [{"n":48,"directed":False}]
    data_hash=hashlib.sha256()
    if not fast:
        a0=np.load(cur.HOME/'tmp'/'direct9.npy',mmap_mode='r')
        assert hashlib.sha256(memoryview(a0)).hexdigest()==load(cur.HOME/'receipts'/'pencil.json')['sha_h9']
    offset=neg=0;logs=[]
    for batch,item in enumerate(rows):
        n=item['n']
        k=np.array(list(range(36))+[35]*4) if item['directed'] else rng.choice(36,size=n,p=p)
        a=np.stack([rng.choice(4095,size=35,replace=False)+1 for _ in range(n)]).astype(np.uint16)
        a[np.arange(35)>=np.asarray(k)[:,None]]=0
        a.sort(axis=1)
        e=rng.integers(1,4096,a.shape,dtype=np.uint16)
        e[a==0]=0
        if item['directed']:
            a[-4:]=np.array([np.arange(1,36),np.arange(4061,4096),np.arange(35)*117+1,np.arange(110,145)])
            e[-4:]=np.array([np.full(35,1),np.full(35,4095),1<<(np.arange(35)%12),np.arange(1,36)])
        pre=hashlib.sha256(a.tobytes()+e.tobytes()).hexdigest()
        M,target=neon["make_mask_bank_and_ref_phase"](rng,a,e)
        if not item['directed']:neg+=target.bit_count()
        digest=neon["table_digest"](M,n)
        if not fast:
            assert digest==item['mask_bank_sha256']
            assert pre==item['support_and_values_sha256']
        x=exp[a];g=scale["boundary"](a,e,keep_s0=False)
        ix=np.argsort(x,axis=1)
        x=np.take_along_axis(x,ix,axis=1);g=np.take_along_axis(g,ix,axis=1)
        data=np.hstack([x,g]);data_hash.update(data.tobytes())
        s=np.empty_like(data);cur.call(lib.startS,data,s)
        original=np.empty_like(data);initial_mixed=np.empty_like(s)
        probe=np.empty((n,139),np.uint16)
        cur.call(lib.project7,s,ELEM,COORD,original,initial_mixed,probe,np.zeros(84,np.int64))
        assert np.array_equal(initial_mixed,cur.mixed(s))
        del initial_mixed,probe
        if not fast:assert np.array_equal(original,a0[offset:offset+n])
        digestS.update(s.tobytes());digest9.update(original.tobytes())
        if aligned:data=tower.ordered(data)
        aux=Counter()
        scale["masks"](M,aux)
        if aligned:transpose_basis(M,trans)
        for col in M:col[:]=[col[j] for j in virtual]
        neon['anf_transform_bank'](M)
        returned,row=join(data,original,M,target,klass,depth)
        recovered=np.empty_like(s)
        cur.call(lib.after7,returned,ELEM,recovered)
        assert np.array_equal(s,cur.mixed(recovered,True))
        neon['anf_transform_bank'](M,True)
        for col in M:col[:]=[col[j] for j in lookup]
        if aligned:transpose_basis(M,trans,True)
        scale["masks"](M,aux,True)
        assert neon["table_digest"](M,n)==digest
        logs.append(dict(n=n,directed=item["directed"],mask_bank_sha256=digest,support_and_values_sha256=pre))
        if batch==0:ledger=row
        else:assert row==ledger
        offset+=n;M.clear();del M;gc.collect()
        print('VERIFIED joined',offset,ledger['T'],ledger['Q'],round(time.monotonic()-begin,1),flush=True)
    if fast:return
    assert offset==102440 and logs==prior["cohorts"] and neg==prior['negative_target_signs_random']
    assert data_hash.hexdigest()==load(HOME/'receipts'/'fixtures.json')['sha_common']
    assert digestS.hexdigest()==load(cur.R5/'receipts'/'linked_H.json')['initial_sha256']
    h=load(HOME/'receipts'/'end_tower.json')
    assert ledger==h['ledger']
    cur.write("phase",dict(VERIFIED=dict(scope="Mixed simulation from S. H and transfer are unpriced CPU references. Gate sequence h9 to phase and back replayed.",
        ledger=ledger,weighted=102400,directed=40,cohorts=logs,sha_common=data_hash.hexdigest(),sha_moments=digestS.hexdigest(),sha_subset_h9=digest9.hexdigest(),
        negative_phase_shots=neg,HMR_coefficients_weighted=102400*ledger['HMR_per_shot'],phase_errors=0,unpaid_HMR=0,restoration_errors=0,
        peak_RSS_bytes=cur.peak()),PROJECTED=dict(full_T=None,full_Q=None)))
if __name__=="__main__":run(Tower,9)
