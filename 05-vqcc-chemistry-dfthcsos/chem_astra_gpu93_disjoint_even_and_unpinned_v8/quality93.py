# SPDX-License-Identifier: Apache-2.0
"""Read-only validation of reported chemistry, costs, links and resource guards."""
from audit93 import *
import ast,re,math
def check():
    checkenv()
    report=read(HERE/'RESULTS.json')
    audit=read(HERE/'audit.json')
    raw=read(HERE/'raw_replays.json')
    best=read(HERE/'independent_best.json')
    data=read(HERE/'discovery.json')
    schema=read(HERE/'schema_check.json')
    assert schema['validated'] and schema['sha256_discovery']==digest(HERE/'discovery.json')
    assert data['discovery_id']=='D-CHEM-0029' and data['status_tag']=='VERIFIED'
    assert not data['parent_experiment_passed'] and not report['beats_89'] and not (HERE/'best_table.npz').exists()
    for f in HERE.glob('*.py'):
        ast.parse(f.read_text(encoding='utf-8-sig'),filename=str(f))
    for f in ['RESULTS.md','REPRODUCE.md']:
        md=(HERE/f).read_text(encoding='utf8')
        for v in re.findall(r'\]\(([^)]+)\)',md):
            assert v=='SHA256SUMS.txt' or (HERE/v).is_file(),v
    with (HERE/'trials.csv').open(encoding='utf8') as f:trials=list(csv.DictReader(f))
    assert len(trials)==len(raw['records'])==report['trials']==audit['tables']==73
    assert {v['receipt'] for v in trials}==set(audit['documents'])==set(raw['records'])
    assert len(report['passing_tables'])==audit['raw_confirmed']==audit['full_passes']==10
    scores=[]
    for row in trials:
        key=row['receipt']
        x=read(HERE/key);v=x['official'];fresh=raw['records'][key]
        assert v==fresh['official'] and fresh['reference_reparsed'] and fresh['metrics_equal_exactly']
        assert fresh['original_receipt_sha256']==digest(HERE/key)
        assert fresh['sha256']==row['sha256']==digest(HERE/row['archive'])
        assert fresh['process']['CUDA_VISIBLE_DEVICES']=='-1' and not fresh['process']['torch_imported']
        assert x['passes']==exact_pass(v)==(row['passes']=='True')
        assert float(row['e1_mHa'])==1000*v['error_1'] and float(row['e2_mHa'])==1000*v['error_2']
        assert float(row['lambda_eff'])==v['lambda_eff'] and float(row['gap_Ha'])==v['E_gap']
        if x['passes']:
            d=audit['documents'][key]['full']
            assert d['checked']==44190 and d['mutations_rejected']==90 and d['max_width']<=128
            assert not d['phase_residuals'] and not d['z_pow']
            p=read(HERE/row['proof'])
            assert p['archive_sha256']==x['sha256'] and p['ccx']==d['CCX']
            assert [v['ccx'] for v in d['loaders']]==[v['ccx'] for v in p['rows']]
            for op in p['rows']:
                assert digest((HERE/row['proof']).parent/op['proof'])==op['trace_sha256']
            score=v['lambda_eff']*int(row['Q'])*(int(row['T_nl'])+2*d['CCX'])
            assert score==float(row['projected_score'])
            scores.append(score)
        else:assert not row['projected_score'] and not row['full_ccx']
    assert min(scores)==report['best']['projected_score'] and min(scores)>report['certified_reference']['score']
    assert best==read(HERE/report['best']['raw_replay']) and best['passes'] and best['sha256']==digest(HERE/best['path'])
    assert report['best_15_loader_proof']['CCX']==3923 and report['lowest_ccx']['full_ccx']==3886
    assert all(v['outcome']=='NOT RUN' for v in report['disjoint_ladder'] if v['lock_count']==7)
    assert sum(v['outcome']=='PASS' for v in report['disjoint_ladder'])==2
    assert report['resources']['max_cpu_reader_bytes']<1.2*1024**3 and report['resources']['max_host_bytes']<1.2*1024**3
    assert (HERE/'gpu_final.csv').read_text().splitlines()[-1].split(',')[2].strip()=='0 MiB'
    print('OK',len(trials),'raw trials',len(scores),'full passes',min(scores),'score',peak_rss(),'peak bytes')
if __name__=='__main__':check()
