# SPDX-License-Identifier: Apache-2.0
"""Race #143, #140 and table-derived #134 engines. Audit every winning loader."""
import guard143 as guard
guard.setup_apache_paths()
import os,sys,json,time,traceback,gc
from pathlib import Path
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and 'torch' not in sys.modules
import numpy as np
from guard143 import WORK_DIR as ROOT,sha256_file as sha,peak_rss_bytes,safe_dump_json as save
import v10_mega_compile_v143 as new
import v10_mega_compile_b95 as old
from verify143 import decode_kmb,prove_symbolic,verify_single_kmb,verify_family_64shot
import rss144
sys.path.insert(0,str(ROOT/'legacy134'))
import leader,cache89,kmb77,follow100,council96,columns93
rss144.refresh()
assert Path(leader.__file__).parent==ROOT/'legacy134'
def classic(words,k,info):
 assert len(words)==1473
 x,y=columns93.ends(words,k)
 if info['m']==30:
    G=[columns93.pack(v) for v in columns93.gd(words[::8,:5]).T]
    pairs=leader.solve_m8_paired_planes(columns93.dbits(x^y),[],[18,16],77+7919*k,1,96,6)
    ops,meta=cache89.compile_leader_38(words,k,G,pairs_cached=pairs,n_threads=1,n_pref_lock=12,n_keep_anc_override=4,pool=36 if k else 27,cut=19,prefix_start=60,budget=350000,sched_seed=144,verify=False)
    label='cache89'
 elif (info['m'],info['L'])==(16,12):
    council96.aw=words
    label='priority_66'
    rng=np.random.default_rng(k+144)
    for i in range(5):
        row=dict(k=k,method=label,seeds=[79,100],codim=[4,4],shifts=rng.integers(0,64,2).tolist(),flip7=bool(i%2))
        try:ops,meta=follow100.compile100(words,row);break
        except (ValueError,AssertionError):continue
    else:raise ValueError('no legal priority schedule in 5 trials')
 elif (info['m'],info['L'])==(20,15):
    label='balanced_555'
    council96.aw=words
    for row in json.loads((ROOT/'legacy134/schedules.json').read_text()):
        if row['method']!=label:continue
        try:ops,meta=follow100.compile100(words,dict(row,k=k));break
        except (ValueError,AssertionError):continue
    else:raise ValueError('no matching balanced schedule')
 else:raise ValueError('shape outside legacy engine')
 raw=kmb77.encode_kmb(ops)
 ccx=sum(o[0]=='CCX' for o in ops)
 return raw,dict(engine=label,expected_one_way=ccx,ccx=ccx,ccz_if=0),('trajectory' if k else 'strict'),info
def compile_one(folder,words,k):
 out=folder/f'angle_k_{k}.kmb'
 check=folder/f'loader_{k}.json'
 pin=sha(folder/'submission.npz')
 if check.exists():
    prev=json.loads(check.read_text())
    if prev['src']==pin and out.exists() and sha(out)==prev['verify']['sha256']:return
 x,y=columns93.ends(words,k);x=x.copy();y=y.copy()
 info=new.inspect_batch_structure(x,y)
 print('structure',k,info,flush=True)
 options=[];races=[]
 def attempt(label,fn):
    t0=time.monotonic()
    try:
        raw,meta,vmode,_=fn()
        nq,ops=decode_kmb(raw)
        prove_symbolic(ops,nq,x,y,mode=vmode,zero_rels=meta.get('zero_rels'))
        ccx=sum(o[0]=='CCX' for o in ops);ccz=sum(o[0]=='CCZ' for o in ops)
        cost=ccx+ccz*.5
        assert cost==meta['expected_one_way'] and nq<=128 and all(o[0]!='Z_POW' for o in ops)
        row=dict(racer=label,engine=meta['engine'],mode=vmode,ccx=ccx,ccz_if=ccz,expected_one_way=cost,other_costs=meta.get('all_candidate_costs',[]))
        options.append(((cost,ccz),raw,row,meta.get('zero_rels')))
    except Exception as exc:
        row=dict(racer=label,skipped=repr(exc))
        traceback.print_exc()
    row.update(seconds=time.monotonic()-t0,peak_rss=peak_rss_bytes())
    print(row,flush=True);races.append(row);gc.collect()
 attempt('143',lambda:new.compile_best_v143_loader(x,y,n_gl11=2,seed=143+17*k,prefix_budget=36000000))
 if len(words)==1473:attempt('134',lambda:classic(words,k,info))
 attempt('140',lambda:old.compile_best_b95_loader(x,y,n_gl11=0,seed=140+17*k,n_subspaces=12,nseeds_plane=8))
 assert options,races
 _,raw,choice,rels=min(options,key=lambda item:item[0])
 verify=verify_single_kmb(raw,x,y,mode=choice['mode'],zero_rels=rels,salt='144-B'+str(k),repeats=16)
 assert verify['verified'] and verify['mutations_rejected']>0 and verify['qubits']<=128 and not any(verify[j] for j in ('z_pow','word_errors','phase_errors','selection_errors','scratch_errors'))
 out.write_bytes(raw)
 assert sha(out)==verify['sha256']
 save(check,dict(k=k,src=pin,kmb=out.name,races=races,chosen=choice,structure=info,verify=verify,peak_rss=peak_rss_bytes()))
 print('LOADER',k,choice,flush=True)
def main(name,what):
 folder=ROOT/'compiled'/name
 raw=json.loads((ROOT/'receipts'/(name+'.raw.json')).read_text())
 sub=folder/'submission.npz'
 assert raw['sha256']==sha(sub) and raw['chemistry_pass']
 words,shape=new.load_angle_words(sub)
 if what!='family':return compile_one(folder,words,int(what))
 rows=[json.loads((folder/f'loader_{j}.json').read_text()) for j in range(15)]
 for k,r in enumerate(rows):
    alt=ROOT/'alternates'/name
    test=alt/f'loader_{k}.json'
    if test.exists():
        a=json.loads(test.read_text())
        s=a['chosen'];prior=r['chosen']
        assert a['src']==sha(sub) and a['verify']['sha256']==sha(alt/r['kmb'])
        if s not in r['races']:r['races'].append(s)
        if (s['expected_one_way'],s['ccz_if'])<(prior['expected_one_way'],prior['ccz_if']):
            r.update(chosen=s,verify=a['verify'],peak_rss=max(a['peak_rss'],r['peak_rss']))
            (folder/r['kmb']).write_bytes((alt/r['kmb']).read_bytes())
        save(folder/f'loader_{k}.json',r)
 ops=[(folder/r['kmb']).read_bytes() for r in rows]
 assert all(r['src']==sha(sub) and guard.sha256_bytes(b)==r['verify']['sha256'] and r['k']==j for j,(r,b) in enumerate(zip(rows,ops)))
 fam=verify_family_64shot(ops,words,j=5,salt_prefix='V144-FAM',repeats=16,sub_npz=sub,tree_edges=folder/'tree_edges.npy')
 assert fam['verified'] and fam['n_loaders']==15 and fam['shots_per_addr_per_dir']==64 and fam['max_qubits']<=128
 assert not any(fam[j] for j in ('z_pow','word_errors','phase_errors','selection_errors','scratch_errors'))
 assert fam['expected_one_way_pass']==sum(r['chosen']['expected_one_way'] for r in rows)
 save(folder/'compile_manifest.json',dict(records=rows,family_verify=fam,peak_rss=peak_rss_bytes()))
 save(ROOT/'receipts'/(name+'.compiled.json'),dict(name=name,raw_sha=sha(sub),family=fam,peak_rss=peak_rss_bytes()))
 print('FAMILY',name,fam['expected_one_way_pass'],peak_rss_bytes(),flush=True)
if __name__=='__main__':main(*sys.argv[1:])

