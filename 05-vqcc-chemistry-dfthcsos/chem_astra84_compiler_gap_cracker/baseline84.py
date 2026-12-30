# SPDX-License-Identifier: Apache-2.0
from stream84 import *
from planes84 import solve84
def baseline():
    y,r=table('77');m=read(R77/'release/manifest.json')
    for s in m['loaders']:
        k=s['k'];raw=(R77/'release'/s['file']).read_bytes()
        assert digest(raw)==s['sha256']
        # The reference circuit itself, round-tripped through the binary encoder.
        tag='reference_'+str(k)
        if Path('runs/'+tag+'.json').exists():continue
        nq,nb,ops=km.decode_kmb(raw);assert km.encode_kmb(ops)==raw
        a={j:s[j] for j in ('k','mode','W','lo','hi','ccx','hmr')}
        a.update(reference=True)
        if k==1:
            pairs=read('runs/source77_1_pairs.json')['pairs']
            a['fan_weights']=[p[0].bit_count() for p in pairs]
        record(tag,raw,a,*ends(y,k))
    print('baseline',rss(),flush=True)
def native():
    y,r=table('77');k=1;x,z=ends(y,k)
    X=mixes(dbits(x^z),8)[:1472].reshape(184,8,30)[:,1:]
    ps,info=solve84(X,[20,18,16],84,16,2)
    save('runs/native_1_planes.json',dict(info,pairs=ps))
    print('native',len(ps),info,flush=True)
    for seed in [277,177,77,84]:
        try:
            raw,s=lead.compile_leader_38(y,k,gauge(y,8),seed=77,sched_seed=seed,n_threads=1,n_pref_lock=13,lock_slack=21,n_keep_anc_override=2,pairs_cached=(ps,info['codim']),verify=False)
        except (ValueError,AssertionError):continue
        record('native_1',raw,s,x,z,dict(variant='paired84',sched=seed,fan_weights=[p[0].bit_count() for p in ps]))
        return
    raise ValueError('schedule')
if __name__=='__main__':baseline();native()
