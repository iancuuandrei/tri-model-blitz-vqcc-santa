# SPDX-License-Identifier: Apache-2.0
"""Build a no-salt replayable archive and price the exact emitted gates."""
from core84 import *
import io,zipfile,ast
sys.path.insert(0,str(OV.parent))
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1
def model(cc,nq,metrics):
    p=SpinFreeData_V1(R=11,B=127,C=37,N=76,chi=10,beta=7)
    a=p.outer_state_prep_qubit_cost();b=p.inner_state_prep_qubit_cost()
    outer,inner,givens=map(int,[p.outer_state_prep(),p.inner_state_prep(),p.givens_rotations()])
    pers=35+int(a['persistent'])+int(b['persistent'])
    temp=max(int(a['temporary']),int(b['temporary']),nq-46)
    nl=outer+inner+givens
    assert (pers,temp,nl,nq)==(118,287,6439,128)
    assert metrics['gap_in_domain'] and 0<metrics['E_gap']<2*metrics['Lambda']
    assert metrics['E_gap']>3.914898 and metrics['Lambda']>49 and max(metrics['error_1'],metrics['error_2'])<=.02
    tw=nl+2*cc
    score=metrics['lambda_eff']*tw*(pers+temp)
    return dict(angles_qubits=nq,angles_persistent=35,angles_temporary=nq-46,angles_selection=11,CCX_per_pass=cc,
        angles_toffoli=cc*2,T_nonloader=nl,T_outer=outer,T_inner=inner,T_givens=givens,T_walk=tw,persistent=pers,temporary=temp,
        Q=pers+temp,lambda_eff=metrics['lambda_eff'],score=score)
def packet(name,data,compressed):
    z=zipfile.ZipInfo(name,(2026,1,1,0,0,0));z.compress_type=zipfile.ZIP_DEFLATED if compressed else zipfile.ZIP_STORED
    z.create_system=0
    return (z,data)
def npz_bytes(src,y):
    with np.load(src,allow_pickle=False) as z:arr=dict(z)
    e=arr['tree_edges'];arr['angle_words']=y
    arr['U']=reconstruct_u_vectors(y.astype('float64')/64,e)[76:].reshape(11,127,76)
    arr['brot']=np.int64(7)
    out=io.BytesIO()
    with zipfile.ZipFile(out,'w') as f:
        for k in sorted(arr):
            buf=io.BytesIO();np.save(buf,arr[k],allow_pickle=False)
            f.writestr(*packet(k+'.npy',buf.getvalue(),False))
    return out.getvalue()
def eligible(case,k):
    if case=='77':return ['best_77_12'] if k==12 else ['late_77_14'] if k==14 else ['reference_'+str(k)]
    if k in [4,5,6,7,8,10,11,12,13,14]:return [f'late_f10_{k}']
    return [f'stream_{k}']+[f.stem for f in Path('runs').glob(f'better_{k}_*.json')]+[f.stem for f in Path('runs').glob(f'ex_f10_{k}_*.json')]
def selected(case):
    return [min([read('runs/'+t+'.json') for t in eligible(case,k)],key=lambda r:(r['ccx'],r['hmr'],r['ops'])) for k in range(15)]
def state(x):
    return [pack(np.arange(1473)>>j&1) for j in range(11)]+[pack(c>>j&1) for c in x.T for j in range(7)]+[0]*82
def runstate(ops,x,y,nq,nb):
    s=state(x);mask=(1<<1473)-1;ph=[]
    for op in ops:
        g=op[0];j=op[1]
        if g=='CX':s[op[2]]^=s[j]
        elif g=='X':s[j]^=mask
        elif g=='CCX':s[op[3]]^=s[j]&s[op[2]]
        elif g=='HMR':
            if j<46 or op[2]!=len(ph):return False
            ph.append(s[j]);s[j]=0
        elif g=='CZ':ph[op[3]]^=s[j]&s[op[2]]
        elif g=='Z':ph[op[2]]^=s[j]
        elif g=='NEG':ph[j]^=mask
        else:return False
    return s==state(y) and len(ph)==nb and not any(ph)
def audit_bytes(raw,x,y,extra=False):
    nq,nb,ops=km.decode_kmb(raw);assert km.encode_kmb(ops)==raw
    assert 46<=nq<=128 and nb<699050
    for op in ops:
        vals=op[1:-1] if op[0] in ['NEG','HMR','CZ','Z'] else op[1:]
        assert all(0<=q<nq for q in vals) and len(set(vals))==len(vals)
    assert runstate(ops,x,y,nq,nb) and runstate(ops,y,x,nq,nb)
    kill=0
    if extra:
        for op in [('X',11),('X',0),('X',nq-1),('Z',0,0),('HMR',11,nb),('HMR',nq-1,0)]:
            for a,b in [(x,y),(y,x)]:
                assert not runstate(ops+[op],a,b,nq,nb);kill+=1
        # A mutation affecting exactly the last legal address, controlled
        # through a sequence of clean reversible negative-control Toffolis.
        controls=[('X',i) for i in range(11) if not 1472>>i&1]
        stack=[('CCX',0,1,46)]+[('CCX',44+j,j,45+j) for j in range(2,11)]
        for a,b in [(x,y),(y,x)]:
            for hit in [('CX',55,11),('Z',55,0)]:
                assert not runstate(ops+controls+stack+[hit]+stack[::-1]+controls[::-1],a,b,nq,nb);kill+=1
    return dict(nq=nq,hmr=nb,ccx=sum(g[0]=='CCX' for g in ops),ops=len(ops),extra_kills=kill)
def pack_case(case):
    y,r=table(case);src=files[case];reference=read(R77/'verify_logs/verify_default.json')
    if case=='f10':
        post=next(s for s in read(R78/'post_sign_chemistry.json')['archives'] if s['sha256']==sha(src))
        assert post['post_sign_sha256']==digest(y.tobytes())==r['post_sign_sha256']
        assert sha(OV/'verify.py')==r['verifier_hash'] and sha(OV/'scoreinfra/costs_prepare.py')==r['model_hash']
        chem=read(src.with_suffix('.official.json'))
        assert chem['archive_sha256']==sha(src) and chem['passes_chemistry']
        assert chem['input_sha256']['checker']==sha(OV/'scoreinfra/dfthc_math.py')
        assert chem['official']['lambda_eff']==post['official']['lambda_eff']
        metrics=post['official']
    else:
        metrics=reference['metrics']
        assert model(4066,128,metrics)['score']==reference['score']
    rows=selected(case)
    path=Path('f10_sweep10_symbolic.zip' if case=='f10' else 'hybrid77_symbolic.zip')
    sub=npz_bytes(src,y) if case=='f10' else src.read_bytes()
    with zipfile.ZipFile(path,'w') as zipout:
        zipout.writestr(*packet('submission.npz',sub,True))
        for k,s in enumerate(rows):
            assert k==s['k']
            raw=Path('proof/'+s['tag']+'.kmb').read_bytes()
            assert digest(raw)==s['sha256']
            zipout.writestr(*packet(f'angle_k_{k}.kmb',raw,True))
    # Reopen the final artifact, checking the numerical arrays against the actual source.
    with zipfile.ZipFile(path) as zi:
        assert len(zi.namelist())==16 and zi.testzip() is None
        with np.load(io.BytesIO(zi.read('submission.npz')),allow_pickle=False) as z,np.load(src,allow_pickle=False) as p:
            for key in ['tree_edges','W','H1_I','H2_I','Hsym_lower']:assert np.array_equal(z[key],p[key])
            assert np.array_equal(z['angle_words'],y) and z['brot'].item()==7
            assert np.max(abs(reconstruct_u_vectors(y/64,z['tree_edges'])[76:].reshape(11,127,76)-z['U']))<1e-13
        for k,s in enumerate(rows):
            raw=zi.read(f'angle_k_{k}.kmb');assert digest(raw)==s['sha256']
            v=audit_bytes(raw,*ends(y,k),extra=True)
            assert all(v[j]==s[j] for j in ['ccx','nq','hmr','ops'])
            assert s['mutations_total']==s['mutations_rejected']==21
            s.update(extra_kills=v['extra_kills'],file=f'angle_k_{k}.kmb')
    cc=sum(s['ccx'] for s in rows);resources=model(cc,max(s['nq'] for s in rows),metrics)
    receipt=dict(source=str(src),source_sha256=sha(src),post_sign_sha256=digest(y.tobytes()),gauge=r['gauge'],gauge_bank=8 if case=='f10' else 16,
       J=5,brot=7,A=1473,shape=[11,127,37],sign_equivalence_max_error=r.get('err',0),chemistry=metrics,
       chemistry_provenance='matched post_sign_chemistry.json and archive hashes' if case=='f10' else 'reference verify_default.json, identical NPZ',
       chemistry_rerun=False,official_salts_run=0,certified=False,score_kind='symbolic gate replay plus official cost model',
       resources=resources,**resources,counts=[s['ccx'] for s in rows],hmr=sum(s['hmr'] for s in rows),ops=sum(s['ops'] for s in rows),
       checked=15*1473*2,scratch_leaks=0,phase_residuals=0,mutations=sum(s['mutations_total']+s['extra_kills'] for s in rows),
       rejected=sum(s['mutations_rejected']+s['extra_kills'] for s in rows),reference_score=reference['score'],reference_ccx=4066,
       lower_by=reference['score']-resources['score'],submission_npz_sha256=digest(sub),archive=str(path),archive_sha256=sha(path),loaders=rows,peak=rss())
    if case=='f10':
        receipt['baseline_folded']=model(sum(read(f'runs/stream_{k}.json')['ccx'] for k in range(15)),128,metrics)
        receipt['widths_sha256']=sha(src.with_suffix('.widths.json'))
        receipt['constraints_sha256']=sha(src.with_suffix('.constraints.json'))
    save('f10_sweep10_audit.json' if case=='f10' else 'hybrid77_audit.json',receipt)
    print(case,resources,receipt['mutations'],receipt['peak'],flush=True)
if __name__=='__main__':pack_case('f10');pack_case('77')

