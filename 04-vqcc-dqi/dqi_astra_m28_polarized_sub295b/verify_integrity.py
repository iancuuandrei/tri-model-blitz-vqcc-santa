# SPDX-License-Identifier: Apache-2.0
"""Read-only integrity check of the finished local DQI release."""
from pathlib import Path
import csv,hashlib,json,math,statistics,zipfile
root=Path(__file__).resolve().parent
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check():
    expected={}
    for line in (root/'SHA256SUMS.txt').read_text().splitlines():
        h,n=line.split('  ',1)
        assert '/' not in n and '\\' not in n and n not in expected
        expected[n]=h
        assert sha(root/n)==h,n
    with zipfile.ZipFile(root/'evidence.zip') as e,zipfile.ZipFile(root/'source.zip') as z:
        assert e.testzip() is None and z.testzip() is None
        for n in ('RESULTS.md','results.json','draws.csv','chart_invariants.md','comparison.html','METHOD.md','REBUILD.md','SOURCES.json'):
            assert e.read(n)==(root/n).read_bytes()
        files=json.loads(e.read('receipts/archive-manifest.json'))['files']
        assert set(z.namelist())==set(files) and all(hashlib.sha256(z.read(n)).hexdigest()==v for n,v in files.items())
        assert z.read('EXPECTED.sha256').decode().strip()==expected['dqi.kmb']
        assert z.read('LICENSE')==(root/'release-LICENSE').read_bytes() and z.read('NOTICE')==(root/'release-NOTICE').read_bytes()
        assert z.read('METHOD.md')==(root/'METHOD.md').read_bytes() and z.read('REBUILD.md')==(root/'REBUILD.md').read_bytes()
        results=json.loads(e.read('results.json'))
        assert results['source_zip_sha256']==expected['source.zip'] and results['sha256']==expected['dqi.kmb']
        entries=list(csv.DictReader(e.read('draws.csv').decode().splitlines()))
        assert len(entries)==8 and len({(x['verifier'],x['salt']) for x in entries})==8
        official=[];engine=[]
        for r in entries:
            name=r['verifier']; i=int(r['draw'])
            raw=json.loads(e.read(f'focus/receipts/full/{name}-{i}.json'))
            assert raw['circuit_sha256']==expected['dqi.kmb']==r['sha256']
            assert raw['status']==r['status']=='PASS'
            assert raw['verified_shots']==102400 and raw['num_qubits']==889
            assert raw['num_ops']==66851953 and raw['reaction_depth']==38957
            assert raw['max_toffoli_count']==329929
            assert int(r['phase_errors'])==raw['phase_errors'] and int(r['value_errors'])==raw['value_errors']
            charged=sum(raw['shot_operation_counts'][k] for k in ('CCX','CCZ','CSWAP'))/102400
            assert charged==raw['toffoli_count']==float(r['mean_T'])
            assert math.isclose(889**2*charged*raw['repetition_factor'],raw['score'],rel_tol=1e-14)
            if name=='official':
                item=json.loads(e.read(f'focus/receipts/full/verifier-run-{i}.json'))
                assert item['draws'][0]['salt']==r['salt'] and item['workers']==2
                official.append(raw)
            else:
                assert raw['salt']==r['salt']
                engine.append(raw)
        assert len(official)==3 and len(engine)==5
        assert all(all(b[k]==v for k,v in a.items()) for a,b in zip(official,engine[:3],strict=True))
        assert len(set(r['salt'] for r in engine))==5 and [x['value_errors'] for x in engine]==[2,0,1,0,1]
        assert sum(x['phase_errors'] for x in engine)==0
        assert results['unique_shots']==512000 and results['runs']['official']['shots']==307200
        assert len(results['failed_lanes'])==4 and all(x['wrong_scratch_bits']==0 for x in results['failed_lanes'])
        assert all(x['compared_bytes']==597893716 for x in results['rebuild']['runs'])
        for label,runs in [('engine',engine),('official',official)]:
            mean=statistics.mean(r['score'] for r in runs)
            assert mean==results['runs'][label]['mean_score']
            print(label,len(runs),sum(r['verified_shots'] for r in runs),mean)
        print('Checksums',len(expected),'source files',len(z.namelist()),'evidence files',len(e.namelist()))
        print('Verified circuit',expected['dqi.kmb'])
if __name__=='__main__':check()

