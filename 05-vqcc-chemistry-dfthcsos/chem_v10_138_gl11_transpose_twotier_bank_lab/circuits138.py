# SPDX-License-Identifier: Apache-2.0
from twotier_compiler import *
from projection import projector,ORDER
import gc,io
def direct64(raw,x,y,mode='sign'):
    # Full native simulation of both transitions, fresh inputs in each
    # direction. Count actual executed Toffoli-like gates in each block.
    t=time.time()
    mut=mutations(raw,x,y,mode)
    gc.collect()
    circ=km.Circuit.from_file(io.BytesIO(raw),'kmb')
    layout=official.register_layout([circ])
    a=len(x);assert circ.num_qubits<=128
    digest=hashlib.sha256(raw).hexdigest()
    chunks=[]
    for salt in range(4):
        seed=official.initial_seed(digest,'V10-138-'+str(salt))
        addr=np.tile(np.arange(a,dtype=np.int32),16)
        abits=((addr[None,:]>>np.arange(11)[:,None])&1).astype(bool)
        sim=km.Simulator(batch_size=len(addr),debug_print=False,counting_operations=True,seed=seed)
        sim.use_same_registers_as(circ)
        counts=[]
        for inp,out in [(x,y),(y,x)]:
            sim.clear_for_shot();sim.clear_operation_statistics()
            sim.write_across_shots(layout.selection,abits)
            for k,reg in enumerate(layout.words):
                sim.write_across_shots(reg,((inp[addr,k][None,:]>>np.arange(7,dtype='u1')[:,None])&1).astype(bool))
            sim.do(circ)
            official._check_state(sim,circ,layout,abits,'V10-138')
            for k,reg in enumerate(layout.words):
                assert np.array_equal(sim.read_across_shots(reg),((out[addr,k][None,:]>>np.arange(7,dtype='u1')[:,None])&1).astype(bool))
            counts.append(int(sim.operation_statistics().num_toffoli_like))
        chunks.append(dict(seed=str(seed),executed=counts))
        del sim
    totals=np.sum([p['executed'] for p in chunks],axis=0)
    return dict(sha256=digest,qubits=int(circ.num_qubits),shots_per_addr_per_dir=64,word_errors=0,selection_errors=0,scratch_errors=0,phase_errors=0,z_pow=0,mutations=mut,chunks=chunks,totals=totals,observed_mean_one_way=sum(totals)/(128*a),peak_bytes=peak(),seconds=time.time()-t)
def table(a,settings):
    # Deterministic fixtures from either actual source or prefixes of the
    # larger source. For each transition allow a different top-K mask.
    tab=Table(11 if a==1473 else 15)
    q=tab.q[:a].copy().reshape(a,15,5)
    h=np.arange(a)%128
    bank=np.zeros((128,15));np.add.at(bank,h,tab.M[:a])
    prev=np.zeros((a,5),'u1')
    masks=[]
    for j,(K,m,L) in enumerate(settings):
        stiff=np.argsort(-bank[:,j],kind='stable').argsort()<K
        masks.append(stiff)
        use=~stiff[h]
        step=1<<(6-m//5)
        if step>1:
            t=(q[:,j].astype('i2')+32)%128-32
            res=(prev%step).astype('i2')
            v=np.clip(np.rint((t-res)/step),-32//step,32//step-1).astype('i2')*step+res
            q[use,j]=(v[use]%128).astype('u1')
        for b in np.flatnonzero(~stiff):
            ids=np.arange(b,a,128)
            if set(range(len(ids)))<=set(ORDER[:L]):continue
            P=projector(tab.M[ids,j],L)
            delta=q[ids,j]^prev[ids]
            q[ids,j]=prev[ids]^np.bitwise_xor.reduce(P[:,:,None]*delta[None,:,:],axis=1)
        prev=q[:,j]
    return q.reshape(a,75),np.array(masks)
def run_family(a,name,settings):
    dest=W/'circuits'/f'{a}_{name}'
    dest.mkdir(exist_ok=True,parents=True)
    q,masks=table(a,settings)
    if name=='real':
        assert np.array_equal(q,np.load(f'rows{11 if a==1473 else 15}.npz')['q'])
    if not (dest/'words.npz').exists():np.savez(dest/'words.npz',q=q,stiff=masks,settings=settings)
    else:
        with np.load(dest/'words.npz') as prev:
            old=prev['q']
            assert np.array_equal(prev['settings'],settings) and np.array_equal(prev['stiff'],masks)
        if not np.array_equal(q,old):
            # A partial bank can have fewer than L independent allowed
            # monomials. Only replace uncompiled suffixes after validation.
            for i in range(15):
                if (dest/f'angle_k_{i}.json').exists():assert np.array_equal(q[:,:5*(i+1)],old[:,:5*(i+1)])
            np.savez(dest/'words.npz',q=q,stiff=masks,settings=settings)
    x=np.zeros((a,5),'u1')
    records=[]
    for j,y in enumerate(np.split(q,15,axis=1)):
        f=dest/f'angle_k_{j}.kmb';log=f.with_suffix('.json')
        if not log.exists():
            t=time.time()
            K,m,L=settings[j]
            raw,info=compile_loader(x,y,masks[j],m,L,138+j)
            info['compile_seconds']=time.time()-t
            print('built',a,name,j,K,m,L,info['expected_one_way'],len(raw),peak(),flush=True)
            f.write_bytes(raw)
            check=direct64(raw,x,y)
            assert abs(check['observed_mean_one_way']-info['expected_one_way'])<.2
            save(log,dict(j=j,**info,**check))
            print('verified',a,name,j,check['observed_mean_one_way'],check['qubits'],peak(),time.time()-t,flush=True)
        rec=json.loads(log.read_text());assert sha(f)==rec['sha256']
        records.append(rec);x=y
    totals=np.array([r['totals'] for r in records],dtype='int64').sum(0)
    summary=dict(A=a,name=name,settings=settings,words_sha256=hashlib.sha256(q.tobytes()).hexdigest(),
        expected=sum(r['expected_one_way'] for r in records),observed=totals.sum()/(128*a),
        totals=totals,max_Q=max(r['qubits'] for r in records),peak_bytes=max(r['peak_bytes'] for r in records),
        mutations_rejected=sum(len(r['mutations']) for r in records),all_zero_errors=all(
        r['shots_per_addr_per_dir']==64 and not (r['word_errors']+r['selection_errors']+r['phase_errors']+r['scratch_errors']+r['z_pow']) for r in records))
    assert summary['all_zero_errors']
    save(dest/'pass.json',summary)
    print('PASS',summary,flush=True)
def families():
    for a in [1473,1501,1406,1311]:
        yield a,'sparse',[(20,10,1)]*15
    for a in [1473,1501]:
        yield a,'real',[(64,30,12)]*15
    grid=[(K,m,L) for _,m,L in MODES for K in (20,26,32,45,64)]
    for i in [3,0,1,2,4,5,6,7]:
        settings=(grid+grid[:10])[15*i:15*i+15]
        for a in [1473,1501,1406,1311]:
            yield a,f'grid{i}',settings
if __name__=='__main__':
    # Bound native temporary stream lifetime on Windows. Relaunch between
    # chunks via stage138.ps1, one active compiler process at a time.
    done=0
    for a,name,settings in families():
        if sys.argv[1:] and name not in sys.argv[1:]:continue
        if (W/'circuits'/f'{a}_{name}'/'pass.json').exists():continue
        if done==3:sys.exit(42)
        run_family(a,name,settings)
        done+=1
    save('circuit_peak.json',dict(peak_bytes=peak()))
