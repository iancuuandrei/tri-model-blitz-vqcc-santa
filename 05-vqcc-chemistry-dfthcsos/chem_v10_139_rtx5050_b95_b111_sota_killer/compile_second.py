# SPDX-License-Identifier: Apache-2.0
"""Race variable-size 3|8 leaders and 4|7 followers, verify all selected KMB."""
import sys,os,gc,time,json,zipfile,shutil
os.environ['RSS136']='183000000'
import guard136 as guard
sys.modules['guard131']=guard
guard.setup_apache_paths()
from v10_mega_compile import *
from verify136 import decode_kmb,prove_symbolic
root=guard.WORK_DIR
def race(q,j,out):
    dst=out/f'angle_k_{j}.kmb'
    prm=out/f'loader{j}.json'
    prev=q[:,5*j-5:5*j].copy() if j else np.zeros((len(q),5),'u1')
    nxt=q[:,5*j:5*j+5].copy()
    h=sha256_bytes(prev.tobytes()+nxt.tobytes())
    if prm.exists():
        r=json.loads(prm.read_text())
        assert r['hash']==h and r['verify']['sha256']==sha256_bytes(dst.read_bytes())
        return r
    s=inspect_batch_structure(prev,nxt)
    print('start',j,s,flush=True)
    opt=[]
    costs=[]
    def add(name,f):
        t0=time.monotonic()
        try:
            kmb,meta=f()[:2]
            nq,ops=decode_kmb(kmb)
            assert nq<=128 and not any(o[0]=='Z_POW' for o in ops)
            cost=sum(o[0]=='CCX' for o in ops)+.5*sum(o[0]=='CCZ' for o in ops)
            assert cost==meta['expected_one_way']
            prove_symbolic(ops,nq,prev,nxt,mode='sign')
            opt.append((cost,name,kmb))
            costs.append([name,cost])
            print(j,name,cost,nq,round(time.monotonic()-t0,1),guard.peak_rss_bytes(),flush=True)
        except Exception as exc:
            print('engine skipped',j,name,repr(exc),flush=True)
            costs.append([name,str(exc)])
        gc.collect()
    if s['m']>=24:
        add('131_38',lambda:compile_38_cczif(prev^nxt,mode='sign_high',nanchor=4,nseeds_plane=3,cap=20,locksize=12,speed=5,max_ccz=0,seed=139+j))
        add('136_38',lambda:compile_38_g0trim(prev,nxt,g0_cap=8,locksize=8,iq=18,nanchor=5,cap=22,speed=8,seed=139+j,nseeds_plane=10))
        add('136_38fallback',lambda:compile_38_v10(prev,nxt,mode='sign_high',nanchor=4,initial_quads_cap=18,seed=139+j,speed=6,nseeds_plane=5,max_ccz=0))
    if s['m']<24 or not opt:
        add('136_47',lambda:compile_47_v10(prev,nxt,mode='sign',n_gl11=1,n_subspaces=8,max_ccz=0,seed=139+j))
        if s['L']==15:add('131_47',lambda:compile_47_hybrid_cczif(prev^nxt,borrow=True,seed=139+j,n_gl11=0,max_ccz=0))
        else:add('131_47stage',lambda:compile_follower_staged_best(prev^nxt,mode='sign',seed=139+j,try_gl11=1)[1:])
    cost,name,kmb=min(opt)
    dst.write_bytes(kmb)
    v=verify_single_kmb(kmb,prev,nxt,mode='sign',salt='139-'+str(j))
    print('verified',j,cost,name,v['mutations_rejected'],flush=True)
    r=dict(j=j,hash=h,selected=name,structure=s,costs=costs,verify=v)
    safe_dump_json(prm,r)
    return r
def compile139(tag):
    raw=json.loads((root/'receipts'/(tag+'.raw.json')).read_text())
    src=root/'exports'/(tag+'.npz')
    assert raw['chemistry_pass'] and raw['sha256']==guard.sha256_file(src)
    q,shape=load_angle_words(src)
    out=root/'compiled'/(tag+'_v2')
    out.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(src,out/'submission.npz')
    with zipfile.ZipFile(src) as z:(out/'tree_edges.npy').write_bytes(z.read('tree_edges.npy'))
    for j in [0,14,12,10,1,2,3,4,5,6,7,8,9,11,13]:
        race(q,j,out)
        gc.collect()
    family=verify_family_64shot([(out/f'angle_k_{j}.kmb').read_bytes() for j in range(15)],q,sub_npz=out/'submission.npz',tree_edges=out/'tree_edges.npy',salt_prefix='V139-'+tag)
    info=compute_walk_score(shape,family['expected_one_way_pass'],raw['metrics']['lambda_eff'],max_angle_qubits=family['max_qubits'])
    rec=dict(folder=out.name,name=tag,sha256=raw['sha256'],family=family,cost=info,peak=guard.peak_rss_bytes(),mutations=sum(json.loads((out/f'loader{j}.json').read_text())['verify']['mutations_rejected'] for j in range(15)))
    safe_dump_json(root/'receipts'/(tag+'_v2.compiled.json'),rec)
    print(rec['cost'],flush=True)
    if info['walk_score']<259119820.09587416:
        with zipfile.ZipFile(root/'best.zip','w',zipfile.ZIP_DEFLATED) as z:
            for name in ['submission.npz','tree_edges.npy']+[f'angle_k_{j}.kmb' for j in range(15)]:z.write(out/name,name)
            for name in ['LICENSE','NOTICE']:z.write(root/name,name)
        with zipfile.ZipFile(root/'best.zip') as z:assert z.testzip() is None and len(z.namelist())==19
if __name__=='__main__':compile139(sys.argv[1])



