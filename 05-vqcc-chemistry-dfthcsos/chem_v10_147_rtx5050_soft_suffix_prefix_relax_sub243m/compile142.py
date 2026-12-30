# SPDX-License-Identifier: Apache-2.0
"""Run the #140 CLI, racing #134 cache89 on legal 1473-row dense layouts."""
import guard140 as guard
guard.setup_apache_paths()
import os,sys,json,zipfile,shutil,time
from pathlib import Path
import numpy as np
import v10_mega_compile_b95 as mega
from verify140 import prove_symbolic,decode_kmb
from guard140 import WORK_DIR as ROOT,sha256_file as sha,peak_rss_bytes,safe_dump_json as save
assert not os.environ['CUDA_VISIBLE_DEVICES'] and 'torch' not in sys.modules
def compile_table(name):
    src=ROOT/'exports'/(name+'.npz')
    folder=ROOT/'compiled'/name
    folder.mkdir(exist_ok=True,parents=True)
    receipt=json.loads((ROOT/'receipts'/(name+'.raw.json')).read_text())
    assert receipt['sha256']==sha(src) and receipt['chemistry_pass']
    words,shape=mega.load_angle_words(src)
    assert tuple(receipt['shape'])==shape
    npz=folder/'submission.npz';tree=folder/'tree_edges.npy'
    shutil.copyfile(src,npz)
    with zipfile.ZipFile(npz) as ar:
        assert len(ar.namelist())==8
        tree.write_bytes(ar.read('tree_edges.npy'))
    legacy=ROOT/'legacy134'
    os.environ['ASTRA_NATIVE']=str(legacy)
    sys.path.insert(0,str(legacy))
    import cache89,leader,kmb77
    assert Path(cache89.__file__).parent==legacy and Path(leader.__file__).parent==legacy
    import rss142
    print("Working-set limit",rss142.refresh(),flush=True)
    base=mega.compile_best_b95_loader
    k=-1
    races=[]
    def combined(prev,nxt,**kw):
        nonlocal k
        rss142.refresh()
        k+=1
        assert np.array_equal(nxt,words[:,5*k:5*k+5])
        cached=folder/f"loader_{k}_search.json"
        saved=folder/f"angle_k_{k}.kmb"
        if saved.exists() and cached.exists():
            c=json.loads(cached.read_text())
            if c["src"]==sha(src) and c["sha"]==sha(saved):
                races.append(c["race"])
                return saved.read_bytes(),c["meta"],c["vmode"],c["info"]
        raw,meta,vmode,info=base(prev,nxt,**kw)
        item=dict(k=k,mega=meta['expected_one_way'],engine=meta['engine'],other=[])
        if len(words)==1473 and info['m']==30:
            G=[int.from_bytes(np.packbits(v,bitorder='little'),'little') for v in (((words[::8,:5]>>6)^(words[::8,:5]>>5))&1).T]
            d=np.unpackbits((prev^nxt)[...,None],axis=-1,bitorder='little')[:,:,:6].reshape(len(prev),30)
            tic=time.monotonic()
            try:
                pairs=leader.solve_m8_paired_planes(d,[],[18,16],77+7919*k,1,96,6)
                for si,(n,anc,pool,cut,st) in enumerate([(12,4,36,19,60),(10,3,28,18,64)]):
                    try:
                        ops,old=cache89.compile_leader_38(words,k,G,pairs_cached=pairs,n_threads=1,
                            n_pref_lock=n,n_keep_anc_override=anc,pool=pool,cut=cut,prefix_start=st,budget=180000,sched_seed=142+11*si,verify=False)
                        alt=kmb77.encode_kmb(ops)
                        nq,ops=decode_kmb(alt)
                        prove_symbolic(ops,nq,prev,nxt,mode='trajectory')
                        assert nq<=128 and sum(o[0]=='CCX' for o in ops)==old['ccx']
                        item['other'].append(dict(seed=142+11*si,engine='cache89',ccx=old['ccx'],seconds=time.monotonic()-tic))
                        if old['ccx']<meta['expected_one_way']:
                            raw,vmode=alt,'trajectory'
                            meta=dict(engine='cache89',expected_one_way=old['ccx'],ccx=old['ccx'],ccz_if=0,details=old,mega=meta)
                        if old['ccx']<=270:break
                    except Exception as exc:item['other'].append(dict(seed=142+11*si,reason=repr(exc)))
            except Exception as exc:item['other'].append(dict(reason=repr(exc)))
        else:item['constraint']='cache89 specializes in 1473-row, 30-bit dense 3|8 schedules'
        item.update(winner=meta['engine'],cost=meta['expected_one_way'],rss_peak=peak_rss_bytes())
        races.append(item)
        save(folder/'races.json',races)
        save(cached,dict(src=sha(src),sha=guard.sha256_bytes(raw),meta=meta,vmode=vmode,info=info,race=item))
        print('race',item,flush=True)
        return raw,meta,vmode,info
    mega.compile_best_b95_loader=combined
    args=['--input',str(src),'--out',str(folder),'--gl11-shears','3','--verify-shots','64','--lam',str(receipt['metrics']['lambda_eff']),'--sub-npz',str(npz),'--tree-edges',str(tree)]
    assert mega.main(args)==0
    save(folder/"races.json",races)
    cm=json.loads((folder/'compile_manifest.json').read_text())
    family=cm['family_verify']
    assert k==14 and family['verified'] and family['n_loaders']==15 and family['shots_per_addr_per_dir']==64
    for r in cm['records']:
        v=r['verify']
        assert v['verified'] and v['mutations_rejected']>0 and v['qubits']<=128 and not any(v[k] for k in ('z_pow','word_errors','phase_errors','selection_errors','scratch_errors'))
        assert sha(folder/r['kmb'])==v['sha256']
    save(ROOT/'receipts'/(name+'.compiled.json'),dict(name=name,cli=args,raw_sha=sha(src),family=family,peak_rss=peak_rss_bytes()))
if __name__=='__main__':compile_table(sys.argv[1])



