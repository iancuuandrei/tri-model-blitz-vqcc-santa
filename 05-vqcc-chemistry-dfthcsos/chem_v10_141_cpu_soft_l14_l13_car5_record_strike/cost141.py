# SPDX-License-Identifier: Apache-2.0
"""Price the terminal passing wave on each ladder. The winner of the competition
against #134 is processed separately by compile141.py and release141.py."""
from core141 import *
from verify140 import verify_single_kmb,verify_family_64shot,prove_symbolic,decode_kmb
import v10_mega_compile_b95 as mega
mega.NL_TUNED[1473]=()
def price(r):
    n=r['name']; tab=root/'tables'/(n+'.npz')
    assert gd.sha256_file(tab)==r['official']['sha256']
    q,e,w,o=load(tab)
    out=root/('price_'+n);out.mkdir(exist_ok=True)
    tree=out/'tree_edges.npy';np.save(tree,e,allow_pickle=False)
    records=[];family=[]
    for k in range(15):
        p=out/f'angle_k_{k}.kmb'; js=out/f'ver{k}.json'
        if js.exists():
            rec=json.loads(js.read_text())
            assert rec['sha256']==gd.sha256_file(p)
            raw=p.read_bytes()
        else:
            t=time.monotonic()
            b=q[:,5*k:5*k+5];a=q[:,5*k-5:5*k] if k else np.zeros_like(b)
            st=mega.inspect_batch_structure(a,b)
            raw=None
            if st['m']==30 and st['L']==15:
                for seed in range(3):
                    try:
                        raw,meta,vm=mega.compile_38_140(a,b,mode='strict' if k==0 else 'planted',use_t_hyperplane=True,g0_cap=None,iq=22,nanchor=5,cap=22,speed=3.,seed=1410+17*k+seed,nseeds_plane=3,use_beam_dt18=False)
                        break
                    except Exception as exc:print('retry',k,type(exc).__name__,exc,flush=True)
            if raw is None:
                raw,meta,vm,_=mega.compile_best_b95_loader(a,b,n_gl11=0,speed38=3.,seed=1410+17*k,nseeds_plane=4,n_subspaces=10,race_legacy=False)
            nq,ops=decode_kmb(raw)
            assert nq<=128 and all(x[0]!='Z_POW' for x in ops)
            prove_symbolic(ops,nq,a,b,mode='trajectory')
            bad=b.copy();bad[-1,-1]^=1
            muts=[(ops+[('X',0)],b),(ops+[('X',11)],b),(ops+[('X',nq-1)],b),(ops+[('Z',0,0)],b),(ops,bad)]
            for tag in ['CCX','HMR','CZ']:
                idx=next(i for i,op in enumerate(ops) if op[0]==tag)
                muts.append((ops[:idx]+ops[idx+1:],b))
            rejects=0
            for op,bb in muts:
                try:prove_symbolic(op,nq,a,bb,mode='trajectory')
                except (ValueError,AssertionError,IndexError):rejects+=1
            # A deletion may affect only an unreachable branch. Verify the
            # equivalent exhaustive suite in that case.
            if rejects!=len(muts):
                rejects=verify_single_kmb(raw,a,b,mode='trajectory',repeats=16)['mutations_rejected']
            assert rejects>=8
            p.write_bytes(raw)
            rec=dict(k=k,structure=st,ccx=meta['expected_one_way'],engine=meta['engine'],mode=vm,qubits=nq,mutations_rejected=rejects,sha256=gd.sha256_bytes(raw),elapsed=time.monotonic()-t,peak=gd.peak_rss_bytes())
            gd.safe_dump_json(js,rec)
            print(n,k,rec['ccx'],round(rec['elapsed'],2),flush=True)
            del ops,muts
            gc.collect()
        records.append(rec);family.append(raw)
    fam=verify_family_64shot(family,q,j=5,salt_prefix='price141-'+n,repeats=16,sub_npz=tab,tree_edges=tree)
    assert fam['verified'] and fam['max_qubits']<=128 and not fam['z_pow']
    assert fam['expected_one_way_pass']==sum(x['ccx'] for x in records)
    score=mega.compute_walk_score(w.shape,fam['expected_one_way_pass'],r['official']['lambda_eff'],max_angle_qubits=fam['max_qubits'])
    gd.safe_dump_json(out/'result.json',dict(name=n,records=records,family=fam,score=score,peak=gd.peak_rss_bytes()))
    print('verified',n,score,flush=True)
if __name__=='__main__':
    rows=json.loads(Path('ladder.json').read_text())
    for src in ('98','123'):
        passing=[r for r in rows if r['official']['pass_all'] and r['name'].startswith('s'+src+'_B')]
        if passing:
            r=passing[-1]
            if not (root/('price_'+r['name'])/'result.json').exists():price(r)
