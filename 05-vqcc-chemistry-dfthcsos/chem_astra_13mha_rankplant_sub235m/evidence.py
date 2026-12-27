# SPDX-License-Identifier: Apache-2.0
"""Collect the proof and replay receipts without scoring any rejected table."""
from archive import bundle,sha
from pathlib import Path
import json,zipfile
def read(name):return json.loads(Path(name+'.json').read_text())
def store(name,x):Path(name+'.json').write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def proof(name):
    p=read(name+'.proof')
    a=read(name+'.avx512')
    c=read(name+'.compile')
    assert len(p['loaders'])==len(c['loaders'])==15
    assert a['ccx_per_pass']==p['ccx_per_pass']==c['ccx']
    assert a['status']=='PASS' and a['forward_stages']==a['reverse_stages']==15 and a['phase_free'] and a['restores_input']
    assert p['negative_rejections']==240 and p['width']<=128
    for k,item in enumerate(p['loaders']):
        assert item['k']==k and item['qubits']<=128 and item['selection_restored'] and item['workspace_clean']
        assert item['phase_coefficients_zero'] and item['z_pow']==item['word_controls']==0
        assert item['sha256']==sha(Path(name)/f'angle_k_{k}.kmb')==c['loaders'][k]['sha256']
    return dict(ccx=c['ccx'],ccx_by_loader=[r['ccx'] for r in p['loaders']],width=p['width'],avx512=a,
                all_inputs_xor=15,negative_rejections=p['negative_rejections'],word_controls=0,Z_POW=0)

def replay():
    raw=Path('raw_b9')
    out=Path('zip-replay')
    with zipfile.ZipFile('source.zip') as z:
        assert not z.testzip()
        assert all(Path(f).suffix.lower() not in {'.kmb','.kmx','.npz','.npy','.plan','.dll','.exe','.so'} for f in z.namelist())
        assert all((out/f).read_bytes()==z.read(f) for f in z.namelist())
    names=['submission.npz']+[f'angle_k_{k}.kmb' for k in range(15)]
    result={f:dict(original=sha(raw/f),rebuilt=sha(out/raw/f)) for f in names}
    # The official bundle was written with Linux Python. Windows ZipInfo
    # defaults to a different creator OS. Use the same packer and runtime.
    if not (out/'raw_b9.zip').is_file():raise FileNotFoundError('Run the Linux pack_replay.py step first.')
    archive_match=sha(out/'raw_b9.zip')==sha('raw_b9.zip')
    stages=['stage0','cone_195_56','cone_172_53','cone_154_50','cone_140_48','cone_132_46','cone_127_45','cone_127_48']
    match={s:sha(Path(s+'.npz'))==sha(out/(s+'.npz')) for s in stages}
    checks={p:sha(Path('raw_b9.'+p+'.json'))==sha(out/('raw_b9.'+p+'.json')) for p in ['compile','proof','avx512']}
    assert archive_match and all(match.values()) and all(checks.values())
    report=dict(source_sha256=sha(Path('source.zip')),source_extraction_matches=True,archive_match=archive_match,
                members=result,identical=sum(rec['original']==rec['rebuilt'] for rec in result.values()),stages=match,
                proof_file_matches=checks,
                replay_note='The initial post-build proof failed to import rank. The module was present. The unchanged WSL compilation and proof stage was rerun.')
    store('replay',report)
    return report

def research():
    bounds=read('fixed_bounds')
    data=[]
    for tag in ['boost_127_48','boost_127_47','boost_127_46','boost_127_45','boost_111_48']:
        a=read(tag)
        assert [x['sum_r'] for x in a['tests']]==[330,385,410]
        t=a['tests'][0]
        stat=bounds[tag+'_p2']
        assert abs(stat['e2_mHa']-t['calibrated']['e2_mHa'])<1.e-7
        data.append(dict(shape=a['shape'],continuous=a['continuous_mHa'],rounded=a['rounded'],
            rounded_bounds=bounds[tag+'_uncoded'],planted_bounds=stat,
            planted={str(x['sum_r']):x['calibrated'] for x in a['tests']}))
    return dict(audit=read('audit_boost_9_127_48_pos'),optimized_continuous=read('linked_lambda'),
                measured_shapes=data,joint_bounds=read('anchor_bounds'),descent=read('stepped'),
                raw_same_shape={name:read(name) for name in ['origin_2','origin_-1','rawstepped'] if Path(name+'.json').is_file()},
                stress=dict(metrics=read('tail_stress'),numerically_accepted=False,**proof('tail_stress')),
                circuit_diagnostic=dict(table='boost_127_48_p2',numerically_accepted=False,**proof('boost_127_48_p2')))
def finish():
    names=['default','raw-fe76-1f6b','raw-fe76-83c9']
    rep=read('raw_b9.receipt')
    off=[read('raw_b9.'+k) for k in names]
    assert all(t==off[0] and t['status']=='PASS' for t in off)
    assert len({r['derived_seed'] for r in rep['runs']})==3 and rep['total_shots']==234048
    assert max(r['peak_rss_KiB'] for r in rep['runs'])<3*1024**2
    assert sha(Path('raw_b9.zip'))==rep['zip_sha256']
    assert all(sha(Path('raw_b9')/n)==s for n,s in rep['sha256'].items())
    assert off[0]['resources']['angles_toffoli_per_pass']==proof('raw_b9')['ccx']
    result=dict(target_met=False,kaggle_upload=False,official=off[0],receipt=rep,proof=proof('raw_b9'),
                replay=replay(),seven_bit=research(),input_hashes=read('official-inputs'),other_precision=read('raw_b10'))
    store('RESULTS',result)
    print('Official',off[0]['score'],'restored',result['replay']['identical'])
if __name__=='__main__':finish()
