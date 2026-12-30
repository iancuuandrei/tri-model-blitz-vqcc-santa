# SPDX-License-Identifier: Apache-2.0
from working_set import limit_rss
limit_rss(190)
import sys,os,subprocess,time,json,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
P=Path(__file__).resolve().parent
def loader(src,k,alt=0):
 import compile144 as c
 from pool147 import compile_cache89_143
 from priority66_143 import compile_priority66_143
 c.rss144.refresh()
 words,_=c.new.load_angle_words(src)
 x,y=c.columns93.ends(words,k)
 info=c.new.inspect_batch_structure(x.copy(),y.copy())
 args=dict(mode='strict' if k==0 else 'planted',prefix_budget=36000000,seed=143+17*k,max_gap_lock=26)
 if info['m']==30:
    if k in (0,1,3,6,11):
        seed,budget={0:(1210,96),1:(984,88),3:(1261,72),6:(2379,96),11:(1397,72)}[k]
        args.update(prefix_budget=budget*1000000,seed=seed,max_ccz=0)
    if alt:args.update(seed=alt%10000,pose_seed=alt,max_ccz=int(sys.argv[6]),n_keep_anc=int(sys.argv[5]),cut=int(sys.argv[7]),prefix_budget=170000000,n_pref_lock=10,allow_stalls=False,debug=True,max_gap_lock=28)
    os.environ['WIDTH147']=sys.argv[8];os.environ['TRACE147']=sys.argv[4];os.environ['EXTRA147']=str(alt)
    print(k,args,flush=True)
    raw,meta,vmode=compile_cache89_143(x.copy(),y.copy(),**args)
 else:
    args=dict(mode='auto',n_gl11_p66=64,n_axes_b555=10000,n_gl11_hb=1,seed=143+17*k)
    raw,meta,vmode=compile_priority66_143(x.copy(),y.copy(),**args)
 print(meta,flush=True)
 nq,ops=c.decode_kmb(raw)
 c.prove_symbolic(ops,nq,x,y,mode=vmode,zero_rels=meta.get('zero_rels'))
 ccx=sum(o[0]=='CCX' for o in ops);ccz=sum(o[0]=='CCZ' for o in ops)
 assert ccx+ccz*.5==meta['expected_one_way'] and nq<=128 and all(o[0]!='Z_POW' for o in ops)
 v=c.verify_single_kmb(raw,x,y,mode=vmode,zero_rels=meta.get('zero_rels'),salt='147-'+str(k),repeats=16)
 assert v['verified'] and v['mutations_rejected']>0 and v['qubits']<=128 and not any(v[j] for j in ('z_pow','word_errors','phase_errors','selection_errors','scratch_errors'))
 target=P/'pool'/src.stem/str(alt)
 target.mkdir(parents=True,exist_ok=True)
 out=target/f'angle_k_{k}.kmb';out.write_bytes(raw)
 assert c.sha(out)==v['sha256']
 choice=dict(racer='143',engine=meta['engine'],mode=vmode,ccx=ccx,ccz_if=ccz,expected_one_way=ccx+ccz*.5,params=args,stalls=meta.get('stalls'),evictions=meta.get('evictions'))
 c.save(target/f'loader_{k}.json',dict(k=k,src=c.sha(src),kmb=out.name,races=[choice],chosen=choice,structure=info,verify=v,peak_rss=c.peak_rss_bytes(),metadata=meta))
 print('PASS',k,choice,flush=True)
if __name__=='__main__':
 src=Path(sys.argv[1]).resolve()
 if sys.argv[2]=='batch':
    def one(k):
        log=P.parent/'logs'/f'{src.stem}_build{k}.log'
        with open(log,'w') as f:
            rv=subprocess.run([sys.executable,'-B','-u',__file__,str(src),str(k)],stdout=f,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
        print(k,rv.returncode,flush=True)
    with ThreadPoolExecutor(max_workers=5) as pool:list(pool.map(one,[0,11,2,9,13,1,3,6,12,4,5,7,8,10,14]))
 else:loader(src,int(sys.argv[2]),int(sys.argv[3]) if len(sys.argv)>3 else 0)


