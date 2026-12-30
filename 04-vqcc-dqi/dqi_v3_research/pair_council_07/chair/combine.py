# SPDX-License-Identifier: Apache-2.0
"""Joined gate simulation of H and the phase. Only the two tower steps are CPU reference calls."""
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
import json

def forward(fast):
    from series7 import Faster
    if fast:
        rng=np.random.default_rng(prior['seed']);n=48
        k=rng.choice(36,size=n,p=weights())
        a=np.stack([rng.choice(4095,size=35,replace=False)+1 for _ in range(n)]).astype(np.uint16)
        a[np.arange(35)>=np.asarray(k)[:,None]]=0;a.sort(axis=1)
        e=rng.integers(1,4096,a.shape,dtype=np.uint16);e[a==0]=0
        data=np.hstack((exp[a],scale["boundary"](a,e,keep_s0=False)))
        s=np.empty_like(data);cur.call(cur.dll("pencil").startS,data,s)
    else:
        s=np.load(cur.HOME/'tmp'/'moments.npy',mmap_mode='r')[:102440]
        assert cur.sha(s)==cur.load(cur.R5/'receipts'/'linked_H.json')['initial_sha256']
    h=Faster(s);h.series();h.bridge();h.mirror(True)
    a=h.values()
    nd=np.hstack((a[:,:35][:,::-1],a[:,35:]))
    step=h.record()
    assert not any(h.v[840:])
    if not fast:
        old=cur.load(cur.HOME/'receipts'/'series7.json')
        assert cur.sha(nd[:,:35])==old['common']['numerator_sha256']
        assert cur.sha(nd[:,35:])==old['common']['locator_sha256']
        assert step==old['program_each']
    np.save(cur.HOME/'tmp'/('Hout_small.npy' if fast else 'Hout.npy'),nd,allow_pickle=False)
    (cur.HOME/'tmp'/('Hout_small.json' if fast else 'Hout.json')).write_text(json.dumps(dict(VERIFIED=dict(moment_sha=cur.sha(s),pair_sha=cur.sha(nd),program=step))),encoding='utf-8')
    print("VERIFIED H direct",len(s),step['T'],flush=True)
def run(klass=Gates,depth=10,name='end_to_end.json',fast=None):
    lib=cur.dll("pencil")
    transfer=cur.dll("weighted")
    from series7 import Faster
    if fast is None:fast='--fast' in sys.argv
    front=np.load(cur.HOME/'tmp'/('Hout_small.npy' if fast else 'Hout.npy'),mmap_mode='r')
    resume=np.empty_like(front,subok=False)
    h_step=cur.load(cur.HOME/'tmp'/('Hout_small.json' if fast else 'Hout.json'))
    assert cur.sha(front)==h_step['pair_sha']
    h6_hash=hashlib.sha256()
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
        nd=front[offset:offset+n]
        h6=np.empty_like(s);original=np.empty_like(s)
        cur.call(transfer.norm_apply,nd,ELEM,COORD,h6,original,np.empty((n,105),np.uint8),np.zeros(36,np.int64))
        h6_hash.update(h6.tobytes())
        del h6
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
        cur.call(transfer.unweight9,returned,ELEM,recovered)
        assert np.array_equal(nd,recovered)
        resume[offset:offset+n]=recovered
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
    assert digestS.hexdigest()==h_step['moment_sha']
    assert cur.sha(resume)==h_step['pair_sha']
    del front
    gc.collect()
    h=Faster(np.hstack((resume[:,:35][:,::-1],resume[:,35:])))
    del resume
    h.mirror();h.bridge(True);h.series(True)
    assert cur.sha(h.values())==digestS.hexdigest()
    backward=h.record()
    assert backward==h_step['program'] and not any(h.v[840:])
    print("VERIFIED through H inverse",offset,backward["T"],flush=True)
    if fast:return
    assert offset==102440 and logs==prior["cohorts"] and neg==prior['negative_target_signs_random']
    assert data_hash.hexdigest()==load(HOME/'receipts'/'fixtures.json')['sha_common']
    assert digestS.hexdigest()==load(cur.R5/'receipts'/'linked_H.json')['initial_sha256']
    h=load(HOME/'receipts'/'end_tower.json')
    assert ledger==h['ledger']
    assert digest9.hexdigest()==cur.load(cur.HOME/'receipts'/'phase.json')['sha_subset_h9']
    cur.write("combined",dict(VERIFIED=dict(scope="Actual local H and inverse, h9 to phase and back. The two deformed norms and their inverses are word operations. No global T or width claim.",
        H_each_T=backward['T'],H_each_Q=backward['peak_Q'],nd_common_sha=h_step['pair_sha'],h6_common_sha=h6_hash.hexdigest(),
        known_both_T=2*backward['T']+ledger['T'],H_each_HMR=backward['ops']['HMR'],
        HMR_all_priced_weighted=102400*(2*backward['ops']['HMR']+ledger['HMR_per_shot']),
        ledger=ledger,weighted=102400,directed=40,cohorts=logs,sha_common=data_hash.hexdigest(),sha_moments=digestS.hexdigest(),sha_subset_h9=digest9.hexdigest(),
        negative_phase_shots=neg,HMR_coefficients_weighted=102400*ledger['HMR_per_shot'],phase_errors=0,unpaid_HMR=0,restoration_errors=0,
        peak_RSS_bytes=cur.peak()),PROJECTED=dict(full_T=None,full_Q=None)))
if __name__=="__main__":
    if '--forward' in sys.argv:forward('--fast' in sys.argv)
    else:run(Tower,9)
