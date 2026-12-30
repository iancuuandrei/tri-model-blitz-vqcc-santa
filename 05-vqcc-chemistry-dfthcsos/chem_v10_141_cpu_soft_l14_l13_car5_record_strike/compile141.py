# SPDX-License-Identifier: Apache-2.0
from core141 import *
from v10_mega_compile_b95 import compile_best_b95_loader,compute_walk_score
from verify140 import verify_single_kmb,verify_family_64shot
import v10_mega_compile_b95 as mega

# Use staged g0 and T-lift on 3|8. No additional zero-stall prefix depths.
mega.NL_TUNED[1473]=()

import zipfile,shutil
def choose():
    rows=json.loads(Path('fixed.json').read_text())
    if Path('tight.json').exists():rows+=json.loads(Path('tight.json').read_text())
    return min((r for r in rows if r['official']['pass_all']),key=lambda r:r['official']['lambda_eff'])
def main():
    q=load(cases['134'])[0]
    race=[]
    for d in ['race140','release']:Path(d).mkdir(exist_ok=True)
    for k in range(15):
        fn=f'angle_k_{k}.kmb'
        nxt=q[:,5*k:5*k+5]
        prev=q[:,5*k-5:5*k] if k else np.zeros_like(nxt)
        rows=[]
        for d in ['rebuild','race140']:
            p=root/d/fn
            js=root/d/f'ver{k}.json'
            if js.exists():
                row=json.loads(js.read_text())
                assert gd.sha256_file(p)==row['verify']['sha256']
            else:
                start=time.time()
                if d=='rebuild':
                    raw=p.read_bytes()
                    assert gd.sha256_bytes(raw)==gd.sha256_file(gd.DIR_134/'release'/fn)
                    mode='trajectory' if k else 'strict'
                    meta=json.loads((root/d/f'{k}.json').read_text())
                else:
                    raw,meta,mode,structure=compile_best_b95_loader(prev,nxt,n_gl11=0,speed38=(8. if k<3 else 3.),seed=141+17*k,nseeds_plane=4,n_subspaces=6,race_legacy=True)
                    p.write_bytes(raw)
                v=verify_single_kmb(raw,prev,nxt,mode=mode,zero_rels=meta.get('zero_rels'),salt=f'141-{d}-{k}',repeats=16)
                assert v['verified'] and v['qubits']<=128 and v['z_pow']==0 and v['mutations_rejected']>=10
                row=dict(k=k,source=d,verify=v,ccx=v['expected_one_way'],engine=meta.get('engine',meta.get('method')),elapsed=time.time()-start,peak=gd.peak_rss_bytes())
                gd.safe_dump_json(js,row)
                print(d,k,row['ccx'],round(row['elapsed'],2),row['peak'],flush=True)
            rows.append(row)
        win=min(rows,key=lambda a:a['ccx'])
        shutil.copyfile(root/win['source']/fn,root/'release'/fn)
        race.append(dict(k=k,results=rows,winner=win['source'],cost=win['ccx']))
        gd.safe_dump_json('race.json',race)
    print('COST',sum(x['cost'] for x in race),flush=True)
def finalize():
    r=choose()
    sub=root/'release/submission.npz'
    sh=root/'tables'/(r['name']+'.npz')
    assert gd.sha256_file(sh)==r['official']['sha256']
    shutil.copyfile(sh,sub)
    words,e,w,o=load(sub)
    assert np.array_equal(words,load(cases['134'])[0])
    tree=root/'release/tree_edges.npy'
    with zipfile.ZipFile(sub) as z:tree.write_bytes(z.read('tree_edges.npy'))
    kmbs=[(sub.parent/f'angle_k_{k}.kmb').read_bytes() for k in range(15)]
    fam=verify_family_64shot(kmbs,words,j=5,salt_prefix='141-family',repeats=16,sub_npz=sub,tree_edges=tree)
    assert fam['verified'] and fam['max_qubits']<=128 and fam['z_pow']==0
    score=compute_walk_score(w.shape,fam['expected_one_way_pass'],r['official']['lambda_eff'],max_angle_qubits=fam['max_qubits'])
    gd.safe_dump_json('family.json',dict(chosen=r,family=fam,score=score,peak=gd.peak_rss_bytes()))
    print('FAMILY',fam['submission_or_family_sha256'],score,flush=True)
if __name__=='__main__':
    if len(sys.argv)==1:main()
    else:finalize()


