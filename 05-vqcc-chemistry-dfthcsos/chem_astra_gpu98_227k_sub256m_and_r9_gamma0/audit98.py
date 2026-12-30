# SPDX-License-Identifier: Apache-2.0
"""Check all archived receipts, the selected trace digests and the serial GPU chain."""
from receipt92 import *
from orientation import pure
import hashlib,csv
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def audit():
    checkenv()
    base=read('baseline98.json')
    assert base['reference96']['symbolic']['ccx']==3675
    proofs=0;hpeak=0;gpeak=0;allocator=0
    table_count=0;events=0
    for p in HERE.rglob('*.cpu.json'):
        v=read(p)
        if 'official' not in v:continue
        f=p.with_name(p.name[:-9]+'.npz')
        assert f.is_file() and digest(f)==v['sha256'],p
        assert exact_pass(v['official'])==v['passes']
        meta=v['process']
        assert meta['CUDA_VISIBLE_DEVICES']=='-1' and not meta['torch_imported']
        hpeak=max(hpeak,meta['peak_host_bytes'])
        table_count+=1
    for p in (HERE/'runs').glob('**/state.json'):
        states.read(p.parent)
    for p in (HERE/'runs').glob('**/cpu.json'):
        v=read(p)
        if 'kind' in v and v['kind']=='continuous':
            assert digest(p.parent/'state.json')==v['state_sha256'] and v['inputs']==PINS
            assert digest(p.parent/'corrected.npz')==v['corrected_sha256']
            assert abs(v['e_c_mHa']-1000*v['official']['error_2'])<1.e-7
            hpeak=max(hpeak,v['process']['peak_host_bytes'])
        elif 'rows' in v:
            assert v['inputs']==PINS
            for z in v['rows']:hpeak=max(hpeak,z['process']['peak_host_bytes'])
    gpu=[]
    for p in sorted((HERE/'runs').glob('*/events.jsonl')):
        ev=[json.loads(s) for s in p.read_text().splitlines()]
        rep=read(p.parent/'report.json')
        assert ev[0]['tag']=='start' and ev[-1]['tag']=='clear'
        assert ev[0]['cache']==digest(HERE/'fci_cache/receipt.json') and not ev[0]['tf32']
        assert '5050' in ev[0]['gpu']
        events+=len(ev)
        host=max(v['peak_host_bytes'] for v in ev)
        alloc=max(v['reserved_peak_MiB'] for v in ev)
        mem=max(v.get('smi_MiB',0) for v in ev)
        assert host<=rep['peak_host_bytes'] and mem==rep['sampled_peak_MiB'] and alloc==rep['allocator_peak_MiB']
        gpeak=max(gpeak,mem);allocator=max(allocator,alloc);hpeak=max(hpeak,rep['peak_host_bytes'])
        gpu.append(dict(stage=p.parent.name,peak_sample_MiB=mem,allocator_MiB=alloc,peak_host_bytes=rep['peak_host_bytes'],seconds=rep['wall_s']))
    assert hpeak<=1038*1024**2 and gpeak<=1500 and allocator<=1190
    for p in (HERE/'arms').glob('*/proof.json'):
        v=read(p)
        assert len(v['rows'])==15 and sum(r['ccx'] for r in v['rows'])==v['ccx']
        assert v['checked']==44190 and v['mutations']==v['killed']==90 and v['max_nq']<=128
        assert v['hmr_residual']==v['z_pow']==0
        assert v['source_sha256']==digest(p.parent/'result.npz')
        for r in v['rows']:
            assert r['sha256']==digest(HERE/r['trace']) and r['word_sha256' if 'word_sha256' in r else 'qhash']==v['word_sha256']
        proofs+=1
    d=read(HERE/'runs/depth/report.json')
    d9=read(HERE/'runs/depth9/report.json')
    for rep,start,steps in [(d,'start137',[152,167,182,197,212,217,227,227]),(d9,'start9',[77,92,107,122,137])]:
        assert [x['steps']//1000 for x in rep['records']]==steps
        for r in rep['records']:
            assert r['source']==digest(HERE/'runs'/('depth/k217' if r['folder']=='k227reset' else start)/'state.json')
            assert r['beta']==1e-5 and r['gamma']==0 and not r['cone']
    top=read('probe_selection.json')
    assert top['winner']==min(top['errors'],key=top['errors'].get)
    lock=read('runs/SHL1280_early/report.json')
    assert lock['source']==top['source'] and lock['waves']==1144 and lock['accepted']==127178
    hist=read('runs/SHL1280_early/cpu.json')['rows']
    assert [r['locked'] for r in hist]==[332,1072,3462,11182,25008,104775]
    for v in hist:
        assert v['vectors']==read('intervals/'+v['state']+'.json')['official']
    end=read('runs/endgame/report.json')
    assert end['source_grid']==hist[-1]['grid_sha256'] and digest('runs/endgame/base.npz')==end['base']
    for p in (HERE/'arms').glob('*/anchor.json'):
        a=read(p);cfg=read(p.parent/'config.json')
        origin=HERE/'runs'/cfg['source_run']
        assert a['same_words'] and a['same_tree'] and digest(origin/'base.npz')==a['base']==cfg['source']
        pin=base['anchor_pins']['joint0_0'] if origin.name=='anchor96' else read(origin/'warm_start.json')['anchor']
        assert a['sha256']==pin
    v=read('independent_best.json')
    proof=read('proof_best.json')
    assert v['passes'] and v['reference_reparsed'] and v['metrics_equal_exactly'] and v['verified_on_export']
    assert proof['source_sha256']==digest('best_submission.npz')==v['sha256']
    assert digest('proof_best.json')==v['proof_sha256']
    q=np.load('best_submission.npz',allow_pickle=False)['angle_words'];pure(q)
    assert proof['word_sha256']==hashlib.sha256(q.tobytes()).hexdigest()
    assert v['projected_score']==(6439+2*proof['ccx'])*405*v['official']['lambda_eff']
    assert read('raw_vectors98.json')['all_metrics_identical'] and len(read('raw_vectors98.json')['endpoints'])==29
    assert hpeak<=1038*1024**2
    assert Path('runs/R9SHL320/report.json').exists()==(read('runs/depth9/k137/cpu.json')['e_c_mHa']<=13.0)
    last=list(csv.reader(Path('gpu_final.csv').read_text().splitlines()))[-1]
    assert last[2].strip()=='0 MiB'
    report=dict(gpu=gpu,host_peak_bytes=hpeak,device_sampled_MiB=gpeak,allocator_MiB=allocator,receipts=table_count,
        gpu_final=last[2].strip(),events=events,proofs=proofs,independent=True,verified=True)
    if '--verify' in sys.argv:assert read('audit98.json')==report
    else:savejson(HERE/'audit98.json',report)
    print(json.dumps(report))
if __name__=='__main__':audit()

