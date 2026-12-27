# SPDX-License-Identifier: Apache-2.0
"""Package the final claim, receipts, comparison profiles, and measured resource limits."""
from pathlib import Path
import hashlib,json,zipfile,csv,shutil
from bundle import D,W,sha,savezip
from audit_result import summarize
R=D/'receipts'
B=W/'rebuild'/D.relative_to(W)
def read(p):return json.loads(Path(p).read_text())
def take(files,key,p):
    assert p.is_file(),p
    assert key not in files
    files[key]=p
def checks(files):
    return ''.join((sha(f) if isinstance(f,Path) else hashlib.sha256(f).hexdigest())+'  '+k+'\n' for k,f in sorted(files.items())).encode('ascii')
def pack():
    result=read(W/'results.json')
    assert result['full_binary_comparison']
    files={}
    take(files,'README.md',W/'profile_notes.md')
    take(files,'research/profile_chart.html',W/'profile_chart.html')
    import csv
    coverage=list(csv.DictReader((B/'profile0/all_calls.csv').open()))
    loops=list(csv.DictReader((B/'profile0/all_loops.csv').open()))
    check=[]
    for row in csv.DictReader((R/'profile_reference/totals.csv').open()):
        name=row['stage']
        left=list(csv.DictReader((B/'profile0'/(name+'.calls.csv')).open()))
        right=list(csv.DictReader((D/'profile0'/(name+'.calls.csv')).open()))
        assert len(left)==len(right)==int(row['calls'])
        # Two extra diagnostic setup lines precede the outermost call.
        assert int(left[0]['call_site'])==int(right[0]['call_site'])+2
        left[0]['call_site']=right[0]['call_site']
        assert left==right
        a=[x for x in coverage if x['stage']==name];l=[x for x in loops if x['stage']==name]
        assert sum(int(x['direct_T'])for x in a)==int(row['raw_T'])
        assert max(int(x['peak'])for x in a)==int(row['peak'])
        check.append(dict(stage=name,functions=len(a),loops=len(l),T=int(row['raw_T']),peak=int(row['peak']),
                          calls_matching_after_outer_line_adjustment=len(left)))
    files['reference/coverage/crosscheck.json']=json.dumps(check,indent=2).encode()
    for i in range(3):
        x=read(R/f'candidate/official-{i}.json');y=read(R/f'candidate/engine-{i}.json')
        assert all(y[k]==v for k,v in x.items())
    for row,project in zip(csv.DictReader((W/'stage_diff.csv').open()),csv.DictReader((R/'screen_projection.csv').open())):
        assert row['stage']==project['stage'] and float(row['candidate_mean_T'])==float(project['after'])
    for p in ['REBUILD.md','METHOD.md','ANATOMY.md','RANK_CERTIFICATE.md','results.json','stage_diff.csv','draws.csv']:
        take(files,p,W/p)
    for name in ['candidate','reference']:
        for p in sorted((R/name).glob('*.json')):
            take(files,name+'/'+p.name,p)
        for p in sorted((R/(name+'_counts')).glob('*.json')):
            take(files,name+'/counts/'+p.name,p)
        for p in sorted((R/('profile_'+name)).glob('*.csv')):
            take(files,name+'/profile/'+p.name,p)
        base=D/('stack' if name=='candidate' else 'control')
        for p in ['input.json','full.resources.json','local/first.resources.json','emission.log','lower.log','lowering.json','jet.json','stages.json','idle_intervals.json','fusion_counts.json']:
            take(files,name+'/build/'+p,base/p)
        for p in (base/'local').glob('*.map.json'):take(files,name+'/build/maps/'+p.name,p)
    for p in ['profile_all.py','test_schedule.py','screen_charges.py','rank_half.py','cosets.cpp','extension_search.py','coset_local.py','rank_neighbors.py']:
        take(files,'research/'+p,D/p)
    for p in ['stack/placement.json','profile0/emission.log','profile0/wires.json','profile0/stages.json','arithmetic.log','jet_test.log','phase6.log','pair.log','check_phase.log']:
        take(files,'research/'+p,D/p)
    for p in ['all_calls.csv','all_loops.csv','emission.log']:
        take(files,'reference/coverage/'+p,B/'profile0'/p)
    for p in ['smoke/smoke.json','rank_window.json','rank_half.json','expansion.json','rank_neighbors.json','schedule.json','arithmetic.json','screen_projection.csv','jet_tests.json','phase6.json','phase_lift.json']:
        take(files,'research/'+p,R/p)
    for p in ['smoke.log','official.log','engine.log','replay.log']:take(files,'candidate/logs/'+p,D/p)
    for p in ('engine','official','replay','unit_schedule'):
        for suffix in ['rc','memory']:take(files,'candidate/limits/'+p+'.'+suffix,R/(p+'.'+suffix))
        assert (R/(p+'.rc')).read_text().strip()=='0'
    for p in ('compiler','macros'):
        for suffix in ['rc','memory']:take(files,'rebuild/'+p+'.'+suffix,B/'receipts'/(p+'.'+suffix))
        assert (B/'receipts'/(p+'.rc')).read_text().strip()=='0'
    for p in ['full.resources.json','local/first.resources.json','emission.log','lower.log','placement.json']:
        take(files,'rebuild/'+p,B/'stack'/p)
    take(files,'rebuild/rebuild.log',W/'rebuild.log')
    for p in ['full','local/jet','local/retained','local/merged','local/first']:
        L=read(D/'stack'/(p+'.resources.json'));M=read(B/'stack'/(p+'.resources.json'))
        assert L==M,(L,M)
    srccheck=read(W/'results.json')
    assert srccheck['circuit_sha256']==sha(W/'dqi.kmb')
    assert srccheck['source_sha256']==sha(W/'source.zip')
    # This file covers the two large payloads, distributed beside evidence.zip.
    files['ARTIFACT_SHA256.txt']=checks({k:W/k for k in ('dqi.kmb','source.zip')})
    files['SHA256SUMS.txt']=checks(files)
    savezip(W/'evidence.zip',files)
    with zipfile.ZipFile(W/'evidence.zip')as z:
        assert z.testzip() is None
        for line in z.read('SHA256SUMS.txt').decode('ascii').splitlines():
            h,k=line.split('  ',1);assert hashlib.sha256(z.read(k)).hexdigest()==h
        assert len(z.namelist())==len(files)
    (W/'SHA256SUMS.txt').write_bytes(checks({k:W/k for k in ('dqi.kmb','source.zip','evidence.zip','METHOD.md','ANATOMY.md','RANK_CERTIFICATE.md','stage_diff.csv','draws.csv','results.json','REBUILD.md')}))
    print('Evidence members',len(files),'hash',sha(W/'evidence.zip'))
if __name__=='__main__':pack()
