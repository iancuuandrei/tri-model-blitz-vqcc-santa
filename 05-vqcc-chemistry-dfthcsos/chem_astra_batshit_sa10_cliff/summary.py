# SPDX-License-Identifier: Apache-2.0
"""Combine independently measured quantities. No extrapolation becomes a candidate score."""
import hashlib,sys,json,zipfile,math,csv,re
from pathlib import Path
from check_release import check,sha,load
def save(p,z):Path(p).write_text(json.dumps(z,indent=2,allow_nan=False)+'\n')
def continuous():
    rows={}
    for p in ['launch.log','deeper.log','toptrain.log','topfinish.log','finaltop.log']:
        if not Path(p).exists():continue
        for line in Path(p).read_text(errors='replace').splitlines():
            m=re.match(r'(r(\d+)b(\d+)c(\d+)) FP64 ([0-9.]+) GPU peak (\d+)',line)
            if m:
                name,r,b,c,e,g=m.groups();r,b,c=map(int,(r,b,c))
                rows[name]=dict(shape=[r,b,c],e2_mHa=1000*float(e),A=76+r*b,unquantized=True,log=p)
    return rows
def results(folder='best',source='tangent12.npz'):
    check(folder,source)
    receipt=load(folder+'.receipt.json')
    proof=load(folder+'.proof.json')
    salts=[load(folder+'.'+s+'.json') for s in receipt['salts']]
    extra=load(folder+'.supplement.json') if Path(folder+'.supplement.json').exists() else dict(verified_shots=0,combined_shots=receipt['total_shots'],peak_rss_KiB=receipt['peak_rss_KiB'])
    selected=load(Path(source).with_suffix('.screen.json'))
    assert all(r['status']=='PASS' for r in salts)
    a=salts[0];res=a['resources']
    checks=[load(p) for p in sorted(Path('.').glob('*.screen.json'))]
    for row in checks:
        assert row['sha256']==sha(row['input'])
    tops=load('top.json')
    grid=load('ranking.json')
    wit=load('witness.json')
    official_floor=46.78617959252637
    G=dict(nonredundant_shapes=grid['unique_nonredundant_shapes'],precision_batch_cases=grid['nonredundant_configs'],
        surplus_representatives=grid['extra_representatives'],random_official_checks=grid['random_official_checks'],
        raw_counts=grid['shape_counts'],prior_98832=load('prior_grid_check.json'),survivors=tops['survivors'],
        top10_estimates=tops['rankings']['10_calibrated'],bounds=load('bounds.json'),Bmin=wit['Bmin'],B9_lower_mHa=wit['witnesses'][8]['lower_mHa'])
    inputs=load('inputs.json')
    actual=dict(receiver=folder+'.zip',sha256=receipt['sha256'],selection_address_bits=10,
        raw_to_npz=selected,verified_score=a['score'],break_243996M=a['score']<243996000,
        below_210M=a['score']<210000000,resources=res,measured_metrics=a['metrics'],salts=receipt['salts'],
        pass_count=len(salts),primary_shots=[s['verified_shots'] for s in salts],primary_total=receipt['total_shots'],shots_per_address=receipt.get('shots_per_salt',[64]*3),
        supplemental_shots=extra['verified_shots'],combined_shots=extra['combined_shots'],cpus=receipt['cpus'],
        peak_rss_KiB=max(receipt['peak_rss_KiB'],extra['peak_rss_KiB']),limit_bytes=receipt['address_space_limit'],
        zero_loader_score_floor=official_floor*res['heuristic_toffoli']*a['num_qubits'],num_qubits=a['num_qubits'],
        toffoli_count=a['toffoli_count'],submission_sha256=a['submission_sha256'])
    loaders=proof['loaders'];recs=[p for r in loaders for p in r['plans']]
    comp=dict(loaders=len(loaders),symbolic_passes=len(loaders),formal_bits=proof['words']*proof['brot'],
        selection_states=1024,ccx_per_pass=proof['ccx_per_pass'],max_width=proof['max_qubits'],
        negative_controls_rejected=proof['mutations_rejected'],z_pow=sum(r['z_pow'] for r in loaders),
        word_controls=sum(r['word_controls'] for r in loaders),measurement_signs=sum(r['measurements'] for r in loaders),
        splits=[r['chosen_split'] for r in loaders],comparisons=len(recs),
        meet_calls=sum(p['meet_calls'] for p in recs),meet_hits=sum(p['meet_hits'] for p in recs),
        c4_windows_selected=sum(p['c4_wins'] for p in recs),walsh_drops=sum(p['walsh_drops'] for p in recs))
    gps=[r for r in checks if 'cuda_abs_delta' in r]
    screen_stats=dict(checked=len(checks),accepted=[z['input'] for z in checks if z['pass_requested_gate']],
        cuda_rechecked=len(gps),max_cuda_delta=max(max(row['cuda_abs_delta'].values()) for row in gps),
        quantized=checks,continuous=continuous())
    summary=dict(task='dfthcsos Real FeMoCo76o113e',scope='chemistry only',uploaded=False,prize_eligibility='not certified',
        from_scratch_numerical_inputs=['FeMoCo76o113e.fcidump','FeMoCo76o113e.fixed_shifts.npz'],
        replay=dict(compilation=load('replay_evidence.json'),numeric=load('cold_evidence.json') if Path('cold_evidence.json').exists() else None),
        hashes=inputs,environment=load('environment.json'),official=actual,compiler=comp,grid=G,experiments=screen_stats)
    save('RESULTS.json',summary)
    print(json.dumps(actual,indent=2));print(comp);print(len(checks),len(gps))
    return summary
if __name__=='__main__':results()



