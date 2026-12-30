# SPDX-License-Identifier: Apache-2.0
"""Astra 101. Prepare the locally adapted numerical modules once in this folder."""
from import101 import A,B,copy,sha,index,X
import json
def source(d,name):
    assert sha(d/name)==index(d)[name]
    dest=X/'derivations.json'
    r=json.loads(dest.read_text()) if dest.exists() else {}
    r[name]=dict(source=d.name,sha256=sha(d/name))
    dest.write_text(json.dumps(r,sort_keys=True,indent=2)+'\n')
    return (d/name).read_text()
def emit(name,s):
    (X/name).write_text('# Astra 101. Adapted for variable shape and physical tail banks. See NOTICE.\n'+s)
def main():
    s=source(A,'tree90.py').replace('from cpu_slot90 import acquire\nacquire()','from working_set import limit_rss\nlimit_rss(1038)')
    s=s[:s.index('def prepare')]+s[s.index('def hierarchy'):s.index("if __name__")]
    emit('tree90.py',s)
    s=source(B,'orientation.py').replace('n<=1473','(n+15)//16<=96')
    emit('orientation.py',s)
    s=source(B,'table_prep77.py').replace('(R, B, C, A, m) == (11, 127, 37, 1473, 75)','(A,m) == (76+R*B,75)')
    emit('table_prep77.py',s)
    s=source(B,'endgame96.py').replace('np.arange(1397).reshape(11,127)','np.arange(len(q)).reshape(*w.shape[:2])').replace('planted_shift(1473)','planted_shift(76+len(q))')
    s=s.replace("    assert best['passes'],best",'''    if not best['passes']:
        savejson(folder/'report.json',dict(status='CHEMISTRY_MISS',source=source,source_grid=meta['rows'][-1]['grid_sha256'],before=before,winner=best['name'],trials=recs,process=cpu_info()))
        print('No passing table',best,flush=True)
        return''')
    emit('endgame96.py',s)
    s=source(B,'lock98.py')
    s=s.replace('points=(332,1072,3462,11182,25008,104775)\ndef early_schedule():','''waves=(240,488,736,984,1044,1144)
def early_schedule(size):
    # Preserve the six fractions of the original grid, along with budgets and wave counts.
    points=np.rint(np.array([332,1072,3462,11182,25008,104775])*(size/104775.)).astype(int)''').replace('counts[983]==11182','counts[983]==points[3]')
    s=s[:s.index("    if mode in ('probe'")]+'''    assert mode in ('probe','early')
    meta=json.loads((parent/'run.json').read_text())
    parent_hash=digest(parent/'state.json')
    assert parent_hash==meta['state_sha256'] and meta['rewrite']['transitions']==14
    z=states.read(parent)
    u,w,e,tie=(z[k] for k in ('u','w','edges','tie'))
    th=angles(u,e)
    assert np.max(abs(dm.reconstruct_u_vectors(th/np.pi,e)-u))<1e-11
    locked=np.zeros_like(th,bool)
    counts=batches(th.size,1)[np.rint(np.linspace(0,319,64)).astype(int)] if mode=='probe' else early_schedule(th.size)
    assert len(set(counts))==len(counts) and counts[-1]==th.size
'''+s[s.index('    eng=Guided'):]
    s=s[:s.index("    if mode in ('relock','focus'):")]+s[s.index('    ledger='):]
    s=s[:s.index("        if mode in ('relock','focus'):")]+'''        eng.set_guide(h,locked,tau)
        if mode=='probe': budget=68 if j<=46 else 54
        else:budget=148 if j<=48 else (114 if j<=984 else 80)
'''+s[s.index('        if j==len(counts)'):]
    s=s[:s.index("        elif mode in ('baseline'")]+"""        elif mode=='early' and j in waves:key='w'+str(j)
"""+s[s.index('        if key or j==1'):]
    s=s.replace("conf={'relock':.72,'focus':.54}.get(mode,.64)",'conf=.64').replace("(1.025 if mode=='focus' else 1.03)",'1.03').replace("{'probe':450,'focus':1000}.get(mode,650)","450 if mode=='probe' else 650").replace("j==1 and mode not in ('focus','relock')","j==1")
    emit('lock101.py',s)
    s=source(B,'ledger98.py')
    s=s[:s.index('def choose(')]+'''if __name__=='__main__':
    checkenv()
    x=Raw();x.dual();raw=load()[0]
    for name in sys.argv[1:]:eval_run(HERE/'runs'/name,x,raw)
'''
    s=s[:s.index("        assert digest(path/'edges.npy')")]+'''        parent=HERE/'runs'/report['source']
        assert digest(parent/'state.json')==report['source_state']
        assert digest(path/'edges.npy')==digest(parent/'edges.npy')
'''+s[s.index('        if prev is not None:'):]
    s=s.replace('            np.savez(folder',"""            from tree101 import verify_signs
            rewrite=verify_signs(q,e)
            np.savez(folder""").replace('rec.update(sign_max_error=err,','rec.update(rewrite=rewrite,sign_max_error=err,')
    emit('ledger101.py',s)
if __name__=='__main__':main()
