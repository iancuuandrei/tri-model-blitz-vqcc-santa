# SPDX-License-Identifier: Apache-2.0
"""Mixed computation by the alternative weighted H, then R6 norms and actual phase with retargeted masks."""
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

from phase import join,transpose_basis
from unit import C0,ROOTS,weight,power
from functools import lru_cache

@lru_cache(None)
def mask_plan():
    # At index i the physical amplitude has an additional factor M(exp[i]).
    # Use the transpose of the corresponding inverse field multiplier.
    schedules=[()]
    plans={}
    for x in exp[1:]:
        factor=weight(int(x))
        if factor not in plans:
            inv=power(factor,4094)
            assert mul(inv,factor)==1
            rows=[mul(inv,1<<i) for i in range(12)]
            wanted=rows.copy();ops=[]
            def add(i,j):rows[j]^=rows[i];ops.append((i,j))
            for i in range(12):
                if not rows[i]>>i&1:add(next(j for j in range(i+1,12) if rows[j]>>i&1),i)
                for j in range(12):
                    if i!=j and rows[j]>>i&1:add(i,j)
            assert rows==[1<<i for i in range(12)]
            for i,j in reversed(ops):rows[j]^=rows[i]
            assert rows==wanted
            plans[factor]=tuple(reversed(ops))
        schedules.append(plans[factor])
    assert len(plans)==512
    return schedules

def mask_change(m,count,reverse=False):
    for i,ops in enumerate(mask_plan()):
        for a,b in (reversed(ops) if reverse else ops):m[b][i]^=m[a][i]
        count["xor"]+=len(ops)

def run(klass=Gates,depth=10,name='end_to_end.json',fast=None):
    lib=cur.dll("close")
    towerlib=cur.dll("weighted")
    table=np.array([weight(i) for i in range(4096)],dtype=np.uint16)
    qs=np.array(ROOTS,np.uint16)
    marker=hashlib.sha256();charge=Counter()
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
        a0=np.load(cur.HOME/'tmp'/'weighted_pair.npy',mmap_mode='r')
        assert hashlib.sha256(memoryview(a0)).hexdigest()==load(cur.HOME/'receipts'/'close.json')['pair_sha']
        ordinary=np.load(cur.HOME/'tmp'/'direct9.npy',mmap_mode='r')
        assert hashlib.sha256(memoryview(ordinary)).hexdigest()==load(cur.HOME/'receipts'/'pencil.json')['sha_h9']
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
        inp=s.copy()
        for i in range(61,-1,-1):inp[:,i+8]^=inp[:,i+1]^vmul(inp[:,i],np.full(n,C0,np.uint16))
        nd=np.empty_like(s);temp=np.empty_like(s)
        cur.call(lib.solve7,inp,qs,nd,np.empty_like(s),temp,np.zeros(97,np.int64))
        assert np.array_equal(inp,temp)
        if not fast:assert np.array_equal(a0[offset:offset+n],nd)
        marker.update(nd.tobytes())
        original=np.empty_like(data)
        cur.call(towerlib.norm_apply,nd,ELEM,COORD,temp,original,np.empty((n,105),np.uint8),np.zeros(36,np.int64))
        if not fast:
            g0=ordinary[offset:offset+n]
            assert np.array_equal(g0[:,:35],original[:,:35])
            shared=table[ELEM[g0[:,:35]&4088]]
            assert np.array_equal(COORD[vmul(ELEM[g0[:,35:]],shared)],original[:,35:])
        data[:,35:]=vmul(g,table[x])
        digestS.update(s.tobytes());digest9.update(original.tobytes())
        if aligned:data=tower.ordered(data)
        aux=Counter()
        scale["masks"](M,aux)
        mask_change(M,charge)
        if aligned:transpose_basis(M,trans)
        for col in M:col[:]=[col[j] for j in virtual]
        neon['anf_transform_bank'](M)
        returned,row=join(data,original,M,target,klass,depth)
        recovered=np.empty_like(s)
        cur.call(towerlib.unweight9,returned,ELEM,temp)
        assert np.array_equal(temp,nd)
        cur.call(lib.restore7,temp,qs,recovered)
        for i in range(62):recovered[:,i+8]^=recovered[:,i+1]^vmul(recovered[:,i],np.full(n,C0,np.uint16))
        assert np.array_equal(s,recovered)
        neon['anf_transform_bank'](M,True)
        for col in M:col[:]=[col[j] for j in lookup]
        if aligned:transpose_basis(M,trans,True)
        mask_change(M,charge,True)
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
    assert charge["xor"]==len(rows)*2*sum(map(len,mask_plan()))
    cur.write("weighted",dict(VERIFIED=dict(scope="Weighted H from 62+8 constraints and the deformed norms are CPU values. Actual h9 and mask-phase gates forward and inverse.",
        weighted_pair_common_sha256=marker.hexdigest(),classical_CX_for_scaling_both=charge['xor']//len(rows),
        ledger=ledger,weighted=102400,directed=40,cohorts=logs,sha_common=data_hash.hexdigest(),sha_moments=digestS.hexdigest(),sha_subset_h9=digest9.hexdigest(),
        negative_phase_shots=neg,HMR_coefficients_weighted=102400*ledger['HMR_per_shot'],phase_errors=0,unpaid_HMR=0,restoration_errors=0,
        peak_RSS_bytes=cur.peak()),PROJECTED=dict(full_T=None,full_Q=None)))
if __name__=="__main__":run(Tower,9)
