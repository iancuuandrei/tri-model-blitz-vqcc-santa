"""Make the result manifest from receipts, freeze hashes and package both runs."""
from pathlib import Path
import hashlib,json,zipfile,io,os
import numpy as np
from mathframe import HERE,N,OFF,CACHE,decode
from tradeoffs import compare

V=OFF/'verifiers'/'dfthcsos'
BASELINE=3355599588.3155375
EXPECTED={
  'verify.py':'0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d',
  'FeMoCo76o113e.fixed_shifts.npz':'7b7facf63fe35a9d9d3d00787ffdb700c863fa845fe4724d7f7c54778151cd87',
  'FeMoCo76o113e.fcidump':'e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd'
}

def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def read(name):return json.loads((HERE/name).read_text())

def package(folder):
    archive=HERE/(folder.name+'.zip')
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for f in sorted(folder.iterdir()):
            info=zipfile.ZipInfo('dfthcsos/'+f.name,(2026,12,25,0,0,0))
            z.writestr(info,f.read_bytes(),compress_type=zipfile.ZIP_DEFLATED,compresslevel=5)
    with zipfile.ZipFile(archive) as z:
        assert len(z.namelist())==26
        for f in folder.iterdir():
            assert z.read('dfthcsos/'+f.name)==f.read_bytes()
    return dict(file=archive.name,sha256=sha(archive),bytes=archive.stat().st_size)

def entry(name,receipt,source,threshold):
    folder=HERE/name
    report=read(receipt)
    assert report['status']=='PASS'
    bits=report['brot']
    assert report['resources']['angles_qubits']<=128
    assert report['metrics']['error_2']<=threshold
    assert len(list(folder.iterdir()))==26
    with np.load(folder/'submission.npz') as data:
        z=data['angle_words']; shape=data['W'].shape
        assert report['verified_shots']==len(z)*64
        _,live=decode(z,data['tree_edges'],bits,live=True)
        nz=np.count_nonzero(abs(data['U'])>1e-14,axis=2)
        _,ix,inv,freq=np.unique(z[N:],axis=0,return_index=True,return_inverse=True,return_counts=True)
        repeated=[np.flatnonzero(inv==i).tolist() for i in np.flatnonzero(freq>1)]
        assert all(len(set(j//shape[1] for j in cluster))>1 for cluster in repeated)
    audit=read(name+'_audit.json')
    costs=read(name+'_costs.json')
    ccx={10:1117,9:2113}[bits]
    assert len(costs)==len(audit['programs'])==25
    assert all(c['counts'].get('Z_POW',0)==0 and c['counts']['CCX']==ccx for c in costs)
    assert all(p['CCX']==ccx and p['qubits']==report['resources']['angles_qubits'] for p in audit['programs'])
    digest=hashlib.sha256()
    for k in range(25):
        digest.update((folder/f'angle_k_{k}.kmb').read_bytes())
    with zipfile.ZipFile(folder/'submission.npz') as zf:
        for key in ('U','W','H2_I','H1_I','Hsym_lower','tree_edges'):
            digest.update(zf.read(key+'.npy'))
    assert digest.hexdigest()==report['submission_sha256']
    assert sum(c['counts']['CCX'] for c in costs)*2==report['resources']['angles_toffoli']
    assert np.isclose(report['lambda_eff']*report['toffoli_count']*report['num_qubits'],report['score'])
    return dict(directory=name,receipt=receipt,initialization=source,shape=list(shape),
                official=report,score_ratio=BASELINE/report['score'],reduction_percent=100*(1-report['score']/BASELINE),
                score_target_met=report['score']<130000000,angle_z_pow=0,
                dictionary=dict(distinct_two_body_words=len(ix),repeated_two_body_indices=repeated,
                max_support_at_1e_minus_14=int(nz.max()),median_support_at_1e_minus_14=float(np.median(nz)),
                exact_unreachable_grid_edges=int(np.sum(~live)),msb_nonzero=int(np.sum(z>=(1<<(bits-1))))),
                checks=dict(symbolic_audit=name+'_audit.json',phase_coefficients=audit['phase_coefficients'],
                            compiler_counts=name+'_costs.json'),
                J_alternatives_design_only=compare(shape,report['lambda_eff'],bits) if bits==10 else None,
                sha256={p.name:sha(p) for p in sorted(folder.iterdir())},zip=package(folder))

def main():
    hashes={str(p.relative_to(V)):sha(p) for p in [V/n for n in EXPECTED]+sorted((V/'scoreinfra').glob('*.py'))}
    for k,s in EXPECTED.items(): assert hashes[k]==s
    primary=entry('submission_sparseframe','verified.json','official sample, 10-bit angular descent and CG refits',.0185)
    score=entry('submission_best_score','best_score_verified.json','local 10-bit warm start, cross-group merges and masked weight refit',.020)
    precision=None
    if (HERE/'verified_9bit.json').is_file() and (HERE/'verified_9bit.json').stat().st_size>0:
        precision=entry('submission_9bit','verified_9bit.json','balanced two-point lift from the primary submission',.0185)
    summary=dict(benchmark='dfthcsos',system='FeMoCo76o113e',status=primary['official']['status'],
        score=primary['official']['score'],comparison_score=BASELINE,
        baseline_source='existing local unmodified verifier receipt in ../island_astra_real_femoco/runs/baseline.json',
        baseline_receipt_sha256=sha(HERE.parent/'island_astra_real_femoco/runs/baseline.json'),
        score_ratio=primary['score_ratio'],best_verified_score=score['official']['score'],
        target=130000000,target_met=False,scope='local default-salt official verifier, no upload',
        primary=primary,lower_score_alternate=score,nine_bit_precision_test=precision,inputs=dict(official=hashes,
        fcidump_bytes=(V/'FeMoCo76o113e.fcidump').stat().st_size,kickmix_sha256=sha(OFF/'kickmix/kickmix.so'),
        cache_sha256={k:sha(CACHE/k) for k in ['femoco_ref_cache.npz','femoco_h2s_eigs.npz']},
        angular_seed_sha256=sha(OFF/'sample_submission/dfthcsos/submission.npz'),
        alternate_seed_sha256=sha(HERE.parent/'island_astra_real_femoco/submission_astra_femoco/submission.npz')),
        shape_grid=dict(notes='Exact SpinFreeData_V1 with ordinary unary designs. Invalid widths remain flagged.',
        rows=sum(1 for _ in open(HERE/'shape_costs.csv'))-1,source='shape_costs.csv',summary=read('costs.json')),
        necessary_conditions=dict(summary=read('bounds.json'),screening='resource_bounds.csv',low_rbc=read('low_rbc.json'),low_rbc_details='low_rbc.csv'),
        numerical_controls=dict(notes='Numerical search on cached H2, no circuit certification of individual controls.',
        frame_trials=read('frame_probes.json'),small_fits=read('small_fits.json'),cheapest_surviving_shape=read('small_best.json'),
        bit_sweep=read('quantized.json'),first_9_bit_refit=read('cg9.json'),second_9_bit_refit=read('final9.json'),
        codebook_fit=read('fit.json'),new_10_bit_refit=read('cg10.json'),rank_screen=read('ranks.json'),
        tuning=read('tuning.json'),resource_designs=read('tradeoffs.json'),interpolation=read('lift.json'),
        eight_bit_audit=read('grid8_audit.json')),
        limitations=['No 25x result. The fixed-shift bound excludes 80x for brot at least 7.',
          'The original-width 8 and 9 bit fits miss. Splitting into 2 or 4 nearby projectors passes numerical gates but increases the row count.',
          'Eight bits has full cached errors and symbolic circuit checks only. Only non-null official receipts certify a run.',
          'Dense orbitals remain. Only four cross-group duplicates survived the chosen fit.',
          'Spectral screens use floating point. Unexcluded shapes need not be feasible.'])
    (HERE/'results_sparseframe.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print('primary',primary['official']['score'],primary['score_ratio'],primary['dictionary'])
    print('alternate',score['official']['score'],score['score_ratio'],score['dictionary'])
    if precision:print('9-bit',precision['official']['score'],precision['score_ratio'],precision['dictionary'])
    print('archives',primary['zip'],score['zip'])

if __name__=='__main__':main()
