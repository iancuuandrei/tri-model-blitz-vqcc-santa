# SPDX-License-Identifier: Apache-2.0
"""Joined gate simulation of H and the phase. Only the first tower step is a CPU reference."""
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

from phase import transpose_basis
import json


sys.path.insert(0,str(cur.HOME/'neon_tower'))
from full_h6_h9 import TowerSim,full_h6_to_leaves,full_leaves_to_h6,unpack16_and_same

def rebuild(c,X,M,held):
    # After the i-th scan the one-hot at position j is the ith upper nibble.
    # The next prefix is identical iff marker i+1+j is set and bits 6,7 match.
    R=c.alloc(16);c.x(R[0]);same=[]
    for i in range(35):
        for j in range(15):
            b=M[i+j];c.x(b);c.ctrl_swap(b,R[j],R[j+1]);c.x(b)
        if i==34:break
        z=c.alloc();m=M[i+1];c.cx(m,z)
        for j in range(1,16):
            b=M[i+1+j];c.cx(m,b);c.ccx(R[j],b,z);c.cx(m,b)
        u=X[i][6:8];v=X[i+1][6:8]
        c.cx_word(u,v);c.x(v[0]);c.x(v[1])
        q=c.alloc()
        with c.and_bit(*v) as t:c.ccx(t,z,q)
        c.x(v[0]);c.x(v[1]);c.cx_word(u,v)
        c.measure(z);c.pay(m)
        for j in range(1,16):
            c.pay(R[j],M[i+1+j]);c.pay(R[j],m)
        c.finish_measure()
        # This list represents symbolic signs, never a data wire or a gate control.
        c.pending=held[i];c.pay(q);c.finish_measure()
        same.append(q)
    # Rightmost set marker names the final position. Erase from low to high.
    for j in range(16):
        m=M[34+j];c.measure(R[j]);c.pay(m)
        for k in range(j+1,16):c.pay(m,R[k])
        c.finish_measure()
    return same

def packed_join(data,h6,bank,target):
    n=len(h6);expected=pack(data);src=pack(h6)
    c=TowerSim(sum(src,[]),n,n_clean=36)
    W=[list(range(12*i,12*i+12)) for i in range(70)]
    X,G=W[:35],W[35:]
    def read(w):return [c.v[j] for j in w]
    def check_live(w):
        ids=sum(w,[])
        assert len(ids)==len(set(ids))==c.live and set(ids)==set(range(876))-c.spare
        assert all(c.v[j]==0 for j in c.spare)
    M,same=full_h6_to_leaves(c,X,G,keep_packed=True)
    down=price(c.o)
    assert c.live==784 and len(M)==50 and len(same)==34 and down==124717
    held=[]
    for w in same:
        c.measure(w);held.append(c.pending);c.pending=None
    check_live([M]+[w[:8] for w in X]+G)
    assert c.live==750 and read(M)==markers16(expected[:35],n)
    assert [read(v[:8]) for v in X]==[v[:8] for v in expected[:35]]
    g=[read(v) for v in G];assert g==expected[35:]
    # The previously checked phase module starts and ends with the very same
    # marker and 20 bits per slot. The displayed high labels are checks only.
    call=phase(unpack(expected[:35],n),unpack(g,n),bank,target)
    assert call['boundary_Q']==750 and call['peak_Q']==876 and call['T']==19215
    same=rebuild(c,X,M,held)
    middle=price(c.o)-down;assert middle==1103 and c.live==784
    full_leaves_to_h6(c,X,G,packed=(M,same))
    unpack16_and_same(c,X,M,same)
    check_live(W)
    assert [read(v) for v in W]==src and not M and not same
    info=c.stats();assert info['HMR_lanes_checked']==n*c.o['HMR']
    up=price(c.o)-middle-down
    ops=Counter(c.o)+Counter(call['ops'])
    assert up==124683 and price(ops)==269718
    return unpack([read(v) for v in W],n),dict(T=price(ops),Q=max(info['Q'],call['peak_Q']),outside_phase_Q=info['Q'],
        down_T=down,rebuild_T=middle,phase_T=call['T'],up_T=up,packing_boundary=750,delayed_across_phase=len(held),
        phase_classical_bits_with_held=call['classical_bits']+len(held),HMR_per_shot=ops['HMR'],quantum_ops=dict(ops),
        outside_phase_sha256=info['ledger_sha256'],restored_wire_order_by_static_relabel=sum(W,[])!=list(range(840)))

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
    assert klass is Tower and depth==6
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

        if not fast:assert np.array_equal(original,a0[offset:offset+n])
        digestS.update(s.tobytes());digest9.update(original.tobytes())
        if aligned:data=tower.ordered(data)
        aux=Counter()
        scale["masks"](M,aux)
        if aligned:transpose_basis(M,trans)
        for col in M:col[:]=[col[j] for j in virtual]
        neon['anf_transform_bank'](M)
        returned,row=packed_join(data,h6,M,target)
        recovered=np.empty_like(s)
        cur.call(transfer.unmask6,returned,ELEM,recovered)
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
    h=cur.load(cur.HOME/'receipts'/'combined.json')
    assert h6_hash.hexdigest()==h['h6_common_sha'] and h_step['pair_sha']==h['nd_common_sha']
    assert logs==h['cohorts'] and neg==h['negative_phase_shots']
    assert digest9.hexdigest()==cur.load(cur.HOME/'receipts'/'phase.json')['sha_subset_h9']
    cur.write("packed6",dict(VERIFIED=dict(scope="Actual H and inverse, packed h6 to phase and back. Only the h0 to h6 boundary and its inverse are CPU references. h9 is an independent fixture check.",
        H_each_T=backward['T'],H_each_Q=backward['peak_Q'],nd_common_sha=h_step['pair_sha'],h6_common_sha=h6_hash.hexdigest(),
        known_both_T=2*backward['T']+ledger['T'],H_each_HMR=backward['ops']['HMR'],
        HMR_all_priced_weighted=102400*(2*backward['ops']['HMR']+ledger['HMR_per_shot']),
        ledger=ledger,weighted=102400,directed=40,cohorts=logs,sha_common=data_hash.hexdigest(),sha_moments=digestS.hexdigest(),sha_subset_h9=digest9.hexdigest(),
        negative_phase_shots=neg,HMR_coefficients_weighted=102400*ledger['HMR_per_shot'],phase_errors=0,unpaid_HMR=0,restoration_errors=0,
        peak_RSS_bytes=cur.peak()),PROJECTED=dict(full_T=None,full_Q=None)))
if __name__=="__main__":
    run(Tower,6)
