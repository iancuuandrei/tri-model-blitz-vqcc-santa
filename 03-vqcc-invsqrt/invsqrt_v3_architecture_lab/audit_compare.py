"""Reproduce the accounting, interface comparisons and q26 witness.
Run after probe_window.py and the three single-shot-per-input vqk replays.
All cuts are zero-based offsets into operations (without register declarations).
Public stage labels are inferred. Their counts are exact for the specified cuts.
"""
import csv,itertools,statistics
from probe_window import classical, N, np, project
from inspect_inv import *

def bits_to_int(q,indices):
    a=np.zeros(N,np.uint32)
    for z in reversed(indices):
        a <<= 1
        a |= np.unpackbits(np.frombuffer(q[z].to_bytes((N+7)//8,'little'),np.uint8),bitorder='little')[:N]
    return a

def certificate(q):
    # Freeze all but 17 non-target coordinates, grouping equal values of the
    # other 15 nonconstant wires. q32, q33 and q35 are zero at this boundary.
    h=[15,16,17,18,19,20,21,34,27,29,14,13,12,11,10,9,8]
    l=[0,1,2,3,4,5,6,7,22,23,24,25,28,30,31]
    assert sorted(h+l+[26,32,33,35])==list(range(36))
    assert all(q[j]==0 for j in (32,33,35))
    base=bits_to_int(q,l)
    labels=bits_to_int(q,[26]+h)
    basis=[4,8,16,32,64,3,257,2689]
    space={0}
    for m in basis:space|={u^m for u in space}
    assert len(space)==256
    need={2*u+e for u in space if u for e in (0,1)}
    witness={}
    # Just a subset is needed to rule out a circuit on the full domain.
    for block in range(51):
        pos=np.flatnonzero(base==block)
        values=labels[pos]
        diff=values[:,None]^values
        found,idx=np.unique(diff,return_index=True)
        for i,j in zip(found,idx):
            i=int(i)
            if i in need:
                a,b=divmod(j,len(pos))
                witness[i]=[int(pos[a]+1),int(pos[b]+1)]
                need.remove(i)
        if not need:break
    assert not need
    for u in space-{0}:
        for e in (0,1):
            x,y=witness[2*u+e]
            assert base[x-1]==base[y-1] and labels[x-1]^labels[y-1]==2*u+e
    # For every nonzero displacement in this 8-dimensional space, q26's
    # difference is witnessed as both 0 and 1. A fixed sequence of t products
    # reads at most 2t linear forms in the initial data plus earlier products.
    # If 2t<8 a nonzero common null direction lies in this space. Inductively
    # all products are unchanged along it, so any output difference is constant.
    doc={'cut':11423,'target':26,'variables_lsb_first':h,'basis':basis,
         'pairs_by_direction':{str(u):[witness[2*u],witness[2*u+1]] for u in sorted(space) if u}}
    (comp/'q26_witness.json').write_text(json.dumps(doc,indent=2)+'\n')
    return dict(dimension=8,displacements=255,pairs=510,min_products_for_separate_restoration=4)

def audit():
    K,P=load('key13'),load('2f35')
    base,other=summarize('key13'),summarize('2f35')
    q37=json.loads((comp/'recheck_Q37.json').read_bytes())
    ctrl=(comp/'control_Q37.kmb').read_bytes()
    assert hashlib.sha256(ctrl).hexdigest()==q37['circuit_sha256']
    control=stats(list(decode(ctrl)))
    assert control['expected']==1412.75 and control['fine']==33 and control['direct_t']==1
    q37['expected_score']=37*(control['expected']+base['charge'])
    with (comp/'manifest.csv').open(encoding='utf-8-sig')as f:
        public=sorted((r for r in csv.DictReader(f) if r['task']=='invsqrt'),key=lambda r:float(r['local_task_score']))
    assert public[0]['sha256']==other['sha256']
    checks={}
    for name in ['key13','2f35','Q37']:
        r=json.loads((comp/('recheck_'+name+'.json')).read_bytes())
        assert r['status']=='PASS' and r['verified_shots']==N and r['failed_shots']==0
        checks[name]={k:r[k] for k in ['score','num_qubits','num_ops','reaction_depth','min_margin_units','circuit_sha256']}
    runs={}
    for name,paths in [('key13',(root/'receipts').glob('official_key13_*.json')),
                       ('2f35',(comp.parent/'atakanaldemir/results').glob('invsqrt*full.json'))]:
        r=[json.loads(p.read_bytes()) for p in sorted(paths)]
        assert len(r)==(3 if name=='key13' else 2)
        assert all(t['status']=='PASS' and t['verified_shots']==64*N and t['circuit_sha256']==checks[name]['circuit_sha256'] for t in r)
        runs[name]=dict(scores=[v['score']for v in r],mean=statistics.mean(v['score'] for v in r))
    parts={'NORM':[(0,940),(32190,len(P))],'ROOT_CENTRE':[(940,2000),(31200,32190)],
           'DIV1_FOLD':[(2000,5542),(26300,31200)],'DIV2':[(5542,8280),(23300,26300)],
           'HO':[(8280,9166),(20900,23300)],'MAIN':[(9166,11900),(13955,20900)],'END':[(11900,13955)]}
    names={'NORM':['NORM'],'ROOT_CENTRE':['ROOT','CENTRE'],'DIV1_FOLD':['DIV1','DIV1_LOW','FOLD_K'],
           'DIV2':['DIV2','DIV2_LOW'],'HO':['FIVE','LIFT','RECOVER'],'MAIN':['BM_HEAD','BM','BM_TAIL'],'END':['END']}
    ledger=json.loads((key/'stages.json').read_bytes())
    assert ledger['kmb_sha256']==base['sha256']
    rows={r['stage']:r for r in ledger['stages']}
    stages={}
    for label,intervals in parts.items():
        left=[sum(rows[x][d] for x in names[label])for d in ('forward','reverse')]
        right=[float(cost(P[i:j])) for i,j in intervals]
        stages[label]=dict(public_intervals=intervals,ours=left,public=right,delta=sum(left)-sum(right))
    assert sum(sum(x['ours']) for x in stages.values())==base['expected']
    assert sum(sum(x['public']) for x in stages.values())==other['expected']
    assert all(a[1]==b[0] for a,b in itertools.pairwise(sorted(sum(parts.values(),[]))))
    windows={'key13':[(8880,11411),(8184,11423)],'2f35':[(14612,17086),(13982,17095)]}
    row_stats={}
    for name,ops in [('key13',K),('2f35',P)]:
        row_stats[name]=[stats(ops[i:j])for i,j in windows[name]]
        i,j=windows[name][0]
        row=[x.i for x in ops[i:j] if x.gate=='CCX' and x.q[0]==15 and x.p==1]
        assert len(row)==12
        costs=[cost(ops[a:b])for a,b in itertools.pairwise(row+[j])]
        assert set(costs)=={Fraction('10.25' if name=='key13' else '9.5')}
    snapshots={}
    for outcome in [0,1]:
        a=classical(K,[414,2604,8880,11423],outcome)
        b=classical(P,[940,5542,9150,12311,14612,17086],outcome)
        diff=0
        for j in range(22):diff|=a[414][j]^b[940][j]
        assert diff==7
        assert a[2604][22:24]+[a[2604][25]]==b[5542][22:25]
        assert b[940][32]==b[5542][32]==b[9150][32]==b[12311][20]==(1<<15)-1
        assert [(x.i,x.gate)for x in P if x.cond==1 or x.dest==1]==[(9151,'HMR'),(12311,'PUSH')]
        assert P[12312].gate=='Z' and P[12312].q==(20,)
        zeros=lambda reg:[i for i,w in enumerate(reg) if not w]
        snapshots[outcome]={'norm_difference_x':[1,2,3],'public_enter_main_q32_x':[1,15],
               'public_end_q20_x':[1,15],'same_folded_scale_bits':True,
               'zero_wires_at_row_start':[zeros(a[8880]),zeros(b[14612])]}
        if outcome==0:
            baseline_cut=a[11423]
            bound=certificate(baseline_cut)
        else:assert baseline_cut==a[11423]
        del a,b
    return {'ranked_public_hashes':len(public),'better_than_key13_default':sum(float(z['local_task_score'])<runs['key13']['scores'][-1] for z in public),
        'source':public[0]['source_notebook_url'],'full_reports':runs,'recheck':checks,'key13':base,'2f35':other,
        'expected_delta':base['score']-other['score'],'stage_estimates':stages,'windows':windows,'window_stats':row_stats,
        'fixed_measurement_probes':snapshots,'q26_bound':bound,'control37':control,'control37_expected':q37['expected_score']}
if __name__=='__main__':
    result=audit()
    (comp/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
    for k in ('full_reports','stage_estimates','q26_bound','fixed_measurement_probes','control37_expected'):print(k,result[k])
