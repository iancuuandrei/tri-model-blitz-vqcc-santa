# SPDX-License-Identifier: Apache-2.0
"""Integrity checks for the delivery directory."""
import csv,hashlib,io,json,zipfile
from pathlib import Path
from statistics import mean
R=Path(__file__).resolve().parent
def read(n):return json.loads((R/n).read_text(encoding='utf-8-sig'))
def audit():
    rpt=read('results.json')
    with zipfile.ZipFile(R/'source.zip') as s,zipfile.ZipFile(R/'evidence.zip') as e:
        assert s.testzip() is None and e.testzip() is None
        assert json.loads(e.read('results.json'))==rpt
        prefix='04-google-quantum-vqcc/sota_strike/'+R.name+'/'
        sources=json.loads(s.read(prefix+'source_manifest.json'))
        assert sources==read('source_manifest.json')
        assert set(s.namelist())=={*sources,prefix+'source_manifest.json'}
        for name,value in sources.items():
            raw=s.read(name)
            assert hashlib.sha256(raw).hexdigest()==value
            if name.startswith(prefix):
                assert raw==(R/name[len(prefix):]).read_bytes(),name
                if name.endswith('.py'): compile(raw,name,'exec')
        for q,box,folder in [(889,rpt,'combined'),(900,rpt['ablation_900'],'combined900')]:
            rows=box['official']
            assert len({r['salt']for r in rows})==3
            assert len(rows)==3 and box['paired_engine_match']
            assert box['mean_T']==mean(i['toffoli_count']for i in rows)
            assert sum(i['verified_shots']for i in rows)==307200
            assert sum(i['value_errors']+i['phase_errors']for i in rows)==box['errors']
            for j,r in enumerate(rows):
                for engine in ('official','engine'):
                    rec=json.loads(e.read('receipts/'+folder+'/'+engine+'-'+str(j)+'.json'))
                    for k,v in r.items():
                        if k!='salt' or engine=='engine':assert rec[k]==v
                    assert rec['circuit_sha256']==box['circuit_sha256']
                    assert rec['num_qubits']==q
                    assert abs(rec['score']-rec['repetition_factor']*q**2*r['toffoli_count'])<0.0002
        print('archives',len(s.namelist()),len(e.namelist()),'receipts agree')
    entries=list(csv.DictReader((R/'width_stages.csv').open()))
    assert sum(int(x['Q889_to_Q900_static_saved'])for x in entries)==rpt['static_T']-rpt['ablation_900']['static_T']
    for q,r in [('889',rpt),('900',rpt['ablation_900'])]:
        total=sum(float(row['combined_Q'+q+'_charged'])for row in entries)
        assert abs(total-r['official'][0]['toffoli_count'])<1e-8
        print('default Q'+q,total)
    for row in (R/'SHA256SUMS.txt').read_text().splitlines():
        h,f=row.split('  ',1)
        with (R/f).open('rb') as s:assert hashlib.file_digest(s,'sha256').hexdigest()==h,f
    print('all declared hashes match')
if __name__=='__main__':audit()

