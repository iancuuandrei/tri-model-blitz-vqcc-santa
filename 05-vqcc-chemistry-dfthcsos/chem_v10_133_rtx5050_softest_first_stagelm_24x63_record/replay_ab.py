# SPDX-License-Identifier: Apache-2.0
"""Independent evaluation on a new raw FCIDUMP parse. No GPU or packed matrix."""
import os,sys,json,gc,time
os.environ['CUDA_VISIBLE_DEVICES']=''
from guard126 import (ROOT,dm,ref,cp,N,load_fixed_shifts,save_json,peak_rss_bytes,
                      validate_tree,sha256_file as sha,audit_mixed_ranks)
import numpy as np
from dfthcsos import verify
def columns(L):
    return np.repeat(np.isin(np.arange(15),list(L)),5)
def read(path):
    with np.load(path,allow_pickle=False) as z:
        return (z['x'],validate_tree(z['edges']),z['W'],z['H2_I'],z['locked'].tolist(),
                json.loads(z['spec'].item()),json.loads(z['record'].item()))
def circuit_constraints(x,L,spec,rec):
    f=columns(L)
    assert np.array_equal(x[:,f],np.rint(x[:,f])) and np.all((x[:,f]>=-32)&(x[:,f]<=31))
    q=np.zeros(x.shape,'u1')
    q[:,f]=(x[:,f].astype(int)%128).astype('u1')
    ranks=audit_mixed_ranks(q)
    assert ranks['same_lane_carriers']
    masks={}
    for key,(r,l) in spec.items():
        j=int(key)
        assert j in L and j-1 in L and ranks['M16'][j]<=r
        d=q[:,j*5:j*5+5]^q[:,j*5-5:j*5]
        count={}
        for mask in ([9,11,13,14,15] if l==10 else [9,11,13]):
            valid=np.arange(0,len(d)-mask,16)
            out=np.zeros((len(valid),5),'u1')
            idx=mask
            while True:
                out^=d[valid+idx]
                if not idx:break
                idx=(idx-1)&mask
            assert not out.any()
            count[str(mask)]=len(valid)
        masks[key]=count
    report={str(j):ranks['M16'][j] for j in L}
    assert report==rec['ranks']
    return dict(mixed_rank=report,omitted_masks_banks=masks)
def resource(w):
    r,b,c=w.shape
    g=cp.SpinFreeData_V1(N=N,R=r,B=b,C=c,chi=10,beta=7)
    a=N+r*b
    costs=[g.outer_state_prep_qubit_cost(),g.inner_state_prep_qubit_cost()]
    persistent=35+sum(int(z['persistent']) for z in costs)
    temp=max(128-35-(a-1).bit_length(),*(int(z['temporary']) for z in costs))
    nl=int(g.outer_state_prep()+g.inner_state_prep()+g.givens_rotations())
    return dict(A=a,Q=persistent+temp,T_nl=nl)
def main():
    second='--rephase' in sys.argv
    start=time.perf_counter()
    assert 'torch' not in sys.modules
    fci=ref.check_fcidump()
    pins=dict(FCIDUMP=sha(fci),fixed_shifts=sha(ref.PACKAGED_FIXED_SHIFTS),math=sha(dm.__file__),verify=sha(verify.__file__),reference=sha(ref.__file__),costs=sha(cp.__file__))
    assert pins['FCIDUMP']=='e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd'
    assert pins['fixed_shifts']=='7b7facf63fe35a9d9d3d00787ffdb700c863fa845fe4724d7f7c54778151cd87'
    assert pins['math']=='ae82898d47a7a86b96378fb906e0f8a9f46003065cf19c7c09952a123b5b5af8'
    assert pins['reference']=='a2d5a63191d655729e29f0fde1e85fe4630bf896a91a63bb894d8d7daf71ed39'
    raw=ref.load_reference(fci)
    for z in raw.values():
        if isinstance(z,np.ndarray):z.flags.writeable=False
    _,S,beta=load_fixed_shifts()
    checks={}
    for path in sorted((ROOT/'waves').glob('*.npz')):
        if path.name.endswith('.tmp.npz') or path.stem.startswith('R5')!=second:continue
        x,e,w,o,L,spec,row=read(path)
        key=path.stem
        assert row['name']==key
        meta=json.loads(path.with_suffix('.json').read_text())
        assert meta['sha256']==sha(path)
        detail=circuit_constraints(x,L,spec,row)
        if '_k' in key and int(key.rsplit('_k',1)[1]):
            chain,k=key.rsplit('_k',1)
            prev=path.with_name(chain+'_k'+str(int(k)-1)+'.npz')
            u,ed,_,_,left,old,_=read(prev)
            assert np.array_equal(e,ed) and L[:len(left)]==left and old.items()<=spec.items()
            assert np.array_equal(x[:,columns(left)],u[:,columns(left)])
            detail['immutable_entries']=int(columns(left).sum()*len(x))
        vectors=dm.reconstruct_u_vectors(x/64,e)
        vectors/=np.linalg.norm(vectors,axis=-1,keepdims=True)
        m=dm.evaluate_dfthc_vectors(vectors,w,o,S,beta,raw,energy_upper=ref.UPPER_ENERGY)
        err=float(m['error_2']*1000)
        d=err-row['e_c']
        print(key,err,d,m['error_1']*1000,m['E_gap'],peak_rss_bytes(),flush=True)
        assert abs(d)<2e-8 and abs(m['lambda_eff']-row['lambda_eff'])<1.e-7
        assert abs(m['error_1']*1000-row['e1_partial'])<2e-7
        checks[key]=dict(sha256=sha(path),shape=list(w.shape),locked=L,official=m,packed_delta_mHa=d,resources=resource(w),**detail)
        gc.collect()
    assert checks
    save_json(ROOT/'receipts'/('raw_rephase.json' if second else 'raw_waves.json'),dict(pins=pins,checks=checks,peak_rss=peak_rss_bytes(),seconds=time.perf_counter()-start,source=sha(__file__),method='evaluate_dfthc_vectors; partial locks only'))
if __name__=='__main__':main()
