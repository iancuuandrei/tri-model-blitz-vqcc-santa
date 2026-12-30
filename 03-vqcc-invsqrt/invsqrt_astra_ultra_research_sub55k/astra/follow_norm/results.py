"""Verify the frozen experimental record, including the fresh package rebuild."""
from env_local import *
from collections import Counter
import zipfile,re
def get(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))
def main():
    variants={}
    ref=get('clean/output/stages.json')
    static=get('package.json')
    assert static['parent_sha256']==digest('cube3-clean.zip')
    assert static['archive_sha256']==digest('norm9475-source.zip')
    with zipfile.ZipFile('norm9475-source.zip')as z:
        assert all(z.read(k)==(Path('verified')/k).read_bytes() for k in z.namelist())
    for name in ['pair3','pair39','pair3x','pair4x','cond','norm9475','fresh','verified']:
        n=get(name+'.native.json')
        assert n['status']=='PASS' and n['failed_shots']==0 and n['verified_shots']==N
        assert n['run']['threads']==1 and n['run']['salt']==''
        assert n['rotation_count']==33 and n['t_count']==1 and n['num_qubits']==36
        assert n['min_margin_units']==61689477 and n['worst_x']==183
        s=get(name+'/output/stages.json')
        assert n['circuit_sha256']==s['kmb_sha256']
        assert s['stages'][1:]==ref['stages'][1:]
        t=s['stages'][0]
        variants[name]=dict(norm=t['expected'],forward=t['forward'],reverse=t['reverse'],peak=t['peak'],
            analytical=s['expected_score'],expected_products=s['expected_toffolis'],
            local=n['score'],operations=n['num_ops'],native_status=n['status'],failed=n['failed_shots'],
            km_sha256=n['circuit_sha256'])

    assert variants['fresh']==variants['norm9475']==variants['verified']
    assert variants['verified']['expected_products']==1449.25
    assert (ref['expected_score']-variants['verified']['analytical'])==81
    for name in ['norm9475','fresh','verified']:
        for k,v in static['artifact_hashes'].items():
            file=HERE/name/k
            if file.exists():assert digest(file)==v
        root=Path(name)/'output'
        dom=get(root/'domain.json')
        assert dom['rows']==N and dom['input_restored'] and dom['scratch_clean']
        assert dom['phase_mismatches']==dom['mask_mismatches']==dom['carry_mismatches']==0
        assert dom['margin']==61689477 and dom['worst_margin_x']==1081836
        mag=get(root/'measurement_proof.json')
        assert mag['domain']==N and mag['measurements']==1237
        assert mag['residual_signs']==0 and mag['scratch_clean'] and mag['input_restored']
        assert len(mag['scenarios'])==8
        assert len({tuple(sorted(x['forced'].items()))for x in mag['scenarios']})==8
        for sc in mag['scenarios']:
            p=sc['proof']
            assert p['nested_assignments']==4 and p['nested_controls']==1
            assert p['domain']==N and p['residual_signs']==0
            assert p['input_restored'] and p['scratch_clean']
            assert p['measurements']==p['external_measurements']+p['local_measurements']
        affine=get(root/'affine_proof.json')
        assert affine['verified_affine_equalities']==6 and affine['rows']==N
        cost=get(root/'cost_proof.json')
        assert cost['expected']==1449.25
        assert len({mag['kmx_sha256'],dom['kmx_sha256'],cost['kmx_sha256'],affine['kmx_sha256'],static['artifact_hashes']['output/invsqrt.kmx']})==1
        assert cost['kmb_sha256']==variants['verified']['km_sha256']
    a,b=get('clean.interface.json'),get('norm9475.interface.json')
    for key in ['fold_id','F_wires','k22_or_w_le_u32','phase_le_u64','forward_operations','leading_classes']:
        assert a[key]==b[key],key
    sym=get('norm9475.symbolic.json')
    assert sym['norm_sha256']==digest('verified/vendor/norm_root.py')==b['norm_sha256']
    assert sym['domain']==N and sym['fixed_and_symbolic_sign_errors']==0 and sym['reverse_products']==42.75
    tape=get('verified.tape.json')
    assert tape['same_prefix_as_cube3']
    rt=Path('verified.roundtrip.log').read_text(encoding='utf-8-sig').splitlines()
    rt0=json.loads(rt[0]);rt1=json.loads('\n'.join(rt[1:]))
    assert rt0['kmb_sha256']==variants['verified']['km_sha256']==rt1['circuit_sha256']
    assert rt1['status']=='PASS' and rt1['verified_shots']==N and rt1['failed_shots']==0 and rt1['run']['threads']==1
    assert rt1['run']['salt']==''
    peaks={}
    for f in Path('.').glob('verified.*.log'):
        raw=f.read_text(encoding='utf-8-sig')
        t=re.search(r'elapsed and peak [0-9.]+ (\d+)',raw)
        u=re.search(r'Maximum resident set size \(kbytes\): (\d+)',raw)
        if t:peaks[f.name]=int(t[1])
        if u:peaks[f.name]=int(u[1])*1024
    assert len(peaks)>=10 and max(peaks.values())<500000000,peaks
    sat={name:dict(Counter(str(row['result'])for row in get(name+'.json')['runs'])) for name in ['ranklift','rankfree','rankdual']}
    save('RESULTS.json',dict(status='PASS',scope='Only the inverse NORM generator differs from cube3; branch proof and package metadata are separate.',
        source=static,baseline=dict(norm=ref['stages'][0],expected_products=ref['expected_toffolis'],expected_score=ref['expected_score']),
        savings=dict(expected_products=2.25,score=81.0),variants=variants,native=get('verified.native.json'),
        roundtrip=rt0,pre_inverse_norm=tape,reverse_algebra=sym,domain=dom,cost=cost,
        proof=dict(scenarios=8,control_combinations_per_scenario=4,static_measurements=mag['measurements'],
           residual_signs=mag['residual_signs'],domain=mag['domain'],affine_equalities=affine['verified_affine_equalities']),
        search=dict(fixed_topology_solver=sat,network_rows=74038,compressed_rows=6204,compressed_pairs_tested=130),
        rss_bytes=peaks,official_run=False))
if __name__=='__main__':main()

