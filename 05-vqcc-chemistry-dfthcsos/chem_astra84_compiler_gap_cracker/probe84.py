from stream84 import *
def launched(k=1,sched=77,desired=13,slack=21):
    y,r=table('f10');d=read(f'runs/stream_{k}_pairs.json')
    code=Path('compiler38_77.py').read_text(encoding='utf8')
    code=code.replace('release_high(protect)\n','''before=len(_span(live_184+R_vecs))
        release_high(protect)
        after=len(_span([v&mask184 for v in q185.values()]+R_vecs))
        if before!=after or n_stream_steers<8:print(k,'iter',n_stream_steers,'emitted',W_cnt-len(unemitted),'unemitted rank',len(_span(R_vecs)), 'keep',len(keep_basis), 'before',before,'after',after,'A',len(anchors_184),'ready',len(ready_halves),flush=True)
''')
    ns=vars(lead).copy()
    exec(compile(code,'profile','exec'),ns)
    raw,st=ns['compile_leader_38'](y,k,r['gauge'],pairs_cached=(d['pairs'],d['d']),verify=False,n_threads=1,n_pref_lock=desired,n_keep_anc_override=9 if k==0 else 2,sched_seed=sched,lock_slack=slack)
    print(st,flush=True)
if __name__=='__main__':launched(1);launched(14);launched(3,984,10,23)
