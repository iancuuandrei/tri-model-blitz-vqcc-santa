# SPDX-License-Identifier: Apache-2.0
"""Check both new builds and the standalone official/native results.
Never materialize a circuit. The digest is computed in bounded chunks."""
from archive36 import *
from statistics import mean
def stream(p):
    with p.open('rb') as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
def builds():
    a,b=ROOT/'cmain',ROOT/'crepro'
    src=sha(ROOT/'source36c.zip')
    man=sha(a/'SOURCES.sha256')
    assert sha(b/'SOURCES.sha256')==man
    first=None
    for fold in (a,b):
        for line in (fold/'SOURCES.sha256').read_text().splitlines():
            val,name=line.split('  ',1)
            assert sha(fold/name)==val,name
        st=read(fold/'dqi.resources.json')
        res=read(fold/'receipts/resources55.json')
        assert st['sha256']==res['sha256']==stream(fold/'dqi.kmb')
        assert st['bytes']==res['bytes']==(fold/'dqi.kmb').stat().st_size
        assert st['Q']==res['Q']==889==st['emitter_peak']
        assert st['num_bits']==res['num_bits']<699050 and res['highest_index']<699050
        assert st['Z_POW']==res['Z_POW']==0
        assert res['S']==70 and res['E']==4095 and res['disjoint']
        assert st['static_T']==res['static_T'] and res['raw_T']==325449
        assert sha(fold/'stack/ordered36.json')==read(ROOT/'receipts/gate.json')['VERIFIED']['ordered_sha']
        if first is None:first=res
        else:assert first==res
    return dict(result=first,byte_identical=True,source_sha256=src,sources_manifest_sha256=man,
        measured_dry_raw=325449,upload=False)
def verify(q):
    p=ROOT/'cmain'
    status=q['result'];t=status['sha256'][:16]
    out=p/'receipts'/t
    salts=['','council5-55-A','council5-55-B','council5-55-C','council5-55-D']
    extra=read(p/'receipts'/'regressions36.json')
    assert extra['new_digest']==status['sha256'] and len(extra['batches'])==3 and extra['trials']==768
    q['regressions']=extra
    audit=read(p/'receipts'/('replay-'+t+'.json'))
    assert audit['target']==status['sha256'] and audit['shots']==4352 and len(audit['cases'])==17
    local={k:sum(len(x[k]) for x in audit['cases'])for k in ('failed_value_lanes','failed_phase_lanes')}
    q['historical']=dict(shots=audit['shots'],**local)
    for name in ['engine','official']:
        r=read(out/(name+'.json'))
        n=5 if name=='engine' else 3
        assert len(r['draws'])==n and r['verified_shots']==102400*n
        for i,e in enumerate(r['draws']):
            w=read(out/(name+'-'+str(i)+'.json'))
            assert all(w[k]==v for k,v in e.items())
            assert w['salt']==salts[i] and w['verified_shots']==102400
            assert w['num_qubits']==889 and w['workers']==2
            assert w['circuit_sha256']==status['sha256']
            assert w['max_toffoli_count']==status['static_T']
            assert w['verifier_sha256']=='f14274bc0943fb9769ddb01131be6063191a15009fe1caf1d4bdd9fd25194e65'
            assert w['kickmix_sha256']=='c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e'
            if name=='official':
                assert e==q['engine']['draws'][i]
                j=w['command'].index('--max-workers')
                assert w['command'][j+1]=='2'
        assert mean(e['toffoli_count']for e in r['draws'])==r['mean_T']
        assert mean(e['score']for e in r['draws'])==r['mean_score']
        for k in ('value_errors','phase_errors'):
            assert r[k]==sum(e[k]for e in r['draws'])
        q[name]=r
    err=extra['failed']+sum(local.values())+sum(q[k]['value_errors']+q[k]['phase_errors']for k in ('official','engine'))
    q['all_zero']=err==0
    q['zero_error_qualified']=err==0 and all(str(r['status']).upper() in ('PASS','SUCCESS','OK') for name in ('engine','official') for r in q[name]['draws'])
    base=read(OLD/'RESULTS.json')
    q['mean_delta']=dict(T=q['official']['mean_T']-base['official_mean_T'],
                         B=(q['official']['mean_score']-base['official_mean_score'])/1e9)
    q['status']='CERTIFIED' if q['zero_error_qualified'] else 'REJECTED'
    return q
if __name__=='__main__':
    q=builds();print('VERIFIED',q)
    if '--builds' not in sys.argv:
        v=verify(q)
        f=ROOT/'QUALIFICATION_C.json'
        if '--freeze' in sys.argv:
            assert not f.exists()
            f.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
        else:assert read(f)==v
        print(v['status'],v['historical'],v['mean_delta'],v['official']['mean_score'])
