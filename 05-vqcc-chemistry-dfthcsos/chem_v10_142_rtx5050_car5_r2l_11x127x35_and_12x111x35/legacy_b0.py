# SPDX-License-Identifier: Apache-2.0
"""Race the exact #134 leader with a bank-zero-compatible quadratic pool."""
from compile142 import *
from verify140 import verify_single_kmb
import traceback
name='z11_polish'
out=ROOT/'legacy_check'
out.mkdir(exist_ok=True)
legacy=ROOT/'legacy134'
os.environ['ASTRA_NATIVE']=str(legacy)
sys.path.insert(0,str(legacy))
import cache89,leader,kmb77
words,shape=mega.load_angle_words(ROOT/'exports'/(name+'.npz'))
nxt=words[:,:5];prev=np.zeros_like(nxt)
G=[int.from_bytes(np.packbits(v,bitorder='little'),'little') for v in (((words[::8,:5]>>6)^(words[::8,:5]>>5))&1).T]
d=np.unpackbits(nxt[...,None],axis=-1,bitorder='little')[:,:,:6].reshape(len(prev),30)
pairs=leader.solve_m8_paired_planes(d,[],[18,16],77,1,96,6)
base=[(1<<184)-1]+[sum(((i>>b)&1)<<i for i in range(184)) for b in range(8)]
capacity=len(leader._span(base+[x&y for x,y in leader.combinations(base,2)]))-len(base)
print('Independent quadratic capacity',capacity,flush=True)
rows=[]
for seed,n,anc,pool,cut,st in [(142,10,4,26,12,60),(153,9,5,23,11,65),(143,12,4,25,15,57)]:
    try:
        assert pool<=capacity
        ops,meta=cache89.compile_leader_38(words,0,G,pairs_cached=pairs,n_threads=1,n_pref_lock=n,n_keep_anc_override=anc,pool=pool,cut=cut,prefix_start=st,budget=400000,sched_seed=seed,verify=False)
        raw=kmb77.encode_kmb(ops)
        v=verify_single_kmb(raw,prev,nxt,mode='strict',salt='142-b0',repeats=16)
        file=out/f'b0_{seed}.kmb'
        file.write_bytes(raw)
        rows.append(dict(seed=seed,pool=pool,meta=meta,verified=v,sha256=sha(file)))
        print('cache89',seed,v['expected_one_way'],peak_rss_bytes(),flush=True)
    except Exception as exc:
        rows.append(dict(seed=seed,pool=pool,error=traceback.format_exc()))
        print(rows[-1],flush=True)
    save(out/'outcomes.json',dict(capacity=capacity,rows=rows,peak_rss=peak_rss_bytes()))

