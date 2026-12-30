# SPDX-License-Identifier: Apache-2.0
"""Final reconciliation. Reads archived source, only small reports from the
circuits, and the original CLI's own per-shot operation counters."""
from pathlib import Path
from statistics import mean
import zipfile,hashlib,json,sys
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def digest(p):
    with p.open('rb') as g:return hashlib.file_digest(g,'sha256').hexdigest()
def compare(folder,name,partial=False):
    rp=ROOT/folder
    res=read(rp/'receipts/resources55.json')
    q=ROOT/('QUALIFICATION_C.json' if folder=='cmain' else 'QUALIFICATION.json')
    src=ROOT/name
    d=res['sha256']
    dest=rp/'receipts'/d[:16]
    h=digest(src)
    if not partial:
        record=read(q)
        assert not record['upload'] and record['byte_identical'] and record['source_sha256']==h
        assert record['result']==res
    with zipfile.ZipFile(src)as z:
        names=z.namelist()
        assert len(names)==len(set(names))
        assert not any(n.lower().endswith(('.kmb','.kmx')) for n in names)
        assert 'LICENSE' in names and 'NOTICE' in names
        for n in names:
            assert not Path(n).is_absolute() and '..' not in Path(n).parts
            with z.open(n) as mf:assert hashlib.file_digest(mf,'sha256').hexdigest()==digest(rp/n)
    script=ROOT.parents[2]/'data/official/verifiers/dqi/verify_submission_dqi.py'
    module=ROOT.parents[2]/'data/official/kickmix/kickmix.so'
    assert digest(script)=='f14274bc0943fb9769ddb01131be6063191a15009fe1caf1d4bdd9fd25194e65'
    assert digest(module)=='c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e'
    assert res['Z_POW']==0 and res['num_bits']==97517 and res['highest_index']==97516
    assert res['Q']==889 and res['static_T']==325132
    assert res['highest_index']<699050 and res['disjoint'] and res['width']==12
    official=[];native=[];zero_factor=None
    for i in range(5):
        e=read(dest/f'engine-{i}.json')
        assert e['circuit_sha256']==d and e['verified_shots']==102400
        assert e['num_ops']==res['ops'] and e['num_qubits']==889 and e['num_bits']==97517
        assert e['verifier_sha256']==digest(script) and e['kickmix_sha256']==digest(module)
        assert e['salt']==['','council5-55-A','council5-55-B','council5-55-C','council5-55-D'][i]
        assert e['reaction_depth']==23798 and e['status']=='PASS'
        cnt=e['shot_operation_counts']
        assert len(cnt)==17 and cnt.get('Z_POW',0)==0
        assert cnt['PUSH_CONDITION']==cnt['POP_CONDITION']
        paid=sum(cnt[k]for k in ('CCX','CCZ','CSWAP'))
        assert e['toffoli_count']==paid/e['verified_shots']
        assert e['repetition_factor']*e['num_qubits']**2*e['toffoli_count']==e['score']
        bad=e['value_errors']+e['phase_errors']
        if not bad:
            if zero_factor is None:zero_factor=e['repetition_factor']
            else:assert zero_factor==e['repetition_factor']
        entry=dict(seed_index=i,shots=102400,charged=paid,errors=bad,all_ops=len(cnt),score=e['score'])
        native.append(entry)
        if i>=3:continue
        official_path=dest/f'official-{i}.json'
        if partial and not official_path.exists():continue
        r=read(official_path)
        keys=set(r)-{'command','seconds'}
        assert all(e[k]==r[k] for k in keys)
        cmd=r['command'];assert cmd[3].endswith('/'+folder+'/dqi.kmb')
        assert cmd[2].endswith('data/official/verifiers/dqi/verify_submission_dqi.py')
        assert cmd[4:]==['--format','kmb','--max-workers','2','--salt',e['salt']]
        official.append(dict(agreed_fields=len(keys),**entry))
    print(folder,len(names),'source members',len(official),'official rows compared',len(native),'native counts',flush=True)
    if partial:return
    assert len(official)==3 and read(dest/'official.json')==record['official'] and read(dest/'engine.json')==record['engine']
    assert record['status']=='REJECTED' and not record['zero_error_qualified']
    lines=(rp/'officialpaged.log').read_text(encoding='utf-8').splitlines()
    peak,=[int(g.split()[-1])for g in lines if g.startswith('Memory peak bytes ')]
    assert peak<3*2**30 and 'Maximum 3221225472'in lines
    assert 'oom_kill 0'in lines and 'oom 0'in lines
    total=mean(r['charged']/r['shots']for r in official)
    score=mean(r['score']for r in official)
    assert total==record['official']['mean_T'] and score==record['official']['mean_score']
    return dict(VERIFIED=dict(binary_sha256=d,source_sha256=h,source_members=len(names),native=native,
        official=official,mean_T=total,score=score,peak_cgroup_bytes=peak,status='REJECTED',
        shared_shots=sum(x['shots'] for x in official),native_distinct_shots=sum(x['shots']for x in native),
        replayed_batches=17,upload=False),
        PROJECTED=dict(fixed_width_zero_errors=zero_factor*889**2*total,
            reduction_mean_T={str(t):total-t*1e9/(zero_factor*889**2) for t in (300,290,280)}))
if __name__=='__main__':
    partial='--partial'in sys.argv
    doc={y:compare(x,'source36'+y+'.zip',partial)for x,y in [('candidate','b'),('cmain','c')]}
    if not partial:
        p=ROOT/'RECONCILE.json'
        if '--freeze' in sys.argv:
            assert not p.exists()
            p.write_text(json.dumps(doc,indent=2,allow_nan=False)+'\n')
        else:assert read(p)==doc
        print('VERIFIED',[(k,v['VERIFIED']['score'])for k,v in doc.items()])
