# SPDX-License-Identifier: Apache-2.0
"""Re-emit both selected archives from the verified tables and recorded decompositions."""
from pack84 import *
from banks84 import assemble
def rebuild():
    items=[]
    for case in ('f10','77'):
        y,r=table(case)
        for k,s in enumerate(selected(case)):
            tag=s['tag'];x,z=ends(y,k)
            if s.get('reference'):
                raw=(R77/f'release/angle_k_{k}.kmb').read_bytes()
                src='unchanged #77 leader'
            elif s['mode']=='3+8':
                d=read(f'runs/stream_{k}_pairs.json')
                raw,new=lead.compile_leader_38(y,k,gauge(y,8),pairs_cached=(d['pairs'],d['d']),verify=False,seed=s['seed'],
                    n_threads=1,n_pref_lock=s['npl'],n_keep_anc_override=s['nka'],sched_seed=s['sched'],lock_slack=s['slack'])
                src='leader re-emission'
            else:
                p=read(f'runs/{tag}_planes.json')
                raw,new=assemble(x,z,p,k,s['seed'],s['use_gauge'],label=s['mode'])
                src='three groups re-emission'
            assert digest(raw)==s['sha256']==sha('proof/'+tag+'.kmb'),(tag,digest(raw),s['sha256'])
            v=audit_bytes(raw,x,z)
            assert v['ccx']==s['ccx'] and v['nq']==s['nq']
            items.append(dict(case=case,k=k,tag=tag,source=src,sha256=digest(raw),peak=rss()))
            print(tag,v['ccx'],rss(),flush=True)
    save('rebuild.json',dict(records=items,peak=rss()))
if __name__=='__main__':rebuild()
