# SPDX-License-Identifier: Apache-2.0
from run161 import *
pins=json.loads(Path('src/pins.json').read_text())
out=Path('release')
tab=out/'submission.npz'
assert g.sha256_file(tab)==pins['selected_sha256']
files=[out/f'angle_k_{k}.kmb' for k in range(15)]
assert [g.sha256_file(p) for p in files]==[row['sha256'] for row in pins['loaders']]
if sys.argv[2]=='family':
    import v10_hybrid_compile_v159 as h
    print(limit.check())
    with np.load(tab,allow_pickle=False) as z:
        words=z['angle_words']
        assert np.array_equal(z['tree_edges'],np.load(out/'tree_edges.npy'))
    result=h.verify_family_64shot([p.read_bytes() for p in files],words,j=5,salt_prefix='v10-161-check',repeats=16,sub_npz=tab,tree_edges=out/'tree_edges.npy')
    assert result['verified'] and result['n_loaders']==15 and result['shots_per_addr_per_dir']==64
    assert result['max_qubits']<=128 and result['total_ccz_if']==0 and result['z_pow']==0
    assert result['word_errors']==result['phase_errors']==result['selection_errors']==result['scratch_errors']==0
    assert result['submission_or_family_sha256']==pins['submission_sha256']
    assert result['expected_one_way_pass']==result['observed_mean_one_way_pass']==pins['ccx']
    assert result['words_sha256']==pins['angle_sha256']
    g.safe_dump_json('verify_logs/family.json',result)
    print('family verified',result['n_loaders'],result['expected_one_way_pass'])
else:
    assert sys.argv[2]=='windows'
    print(limit.check())
    result=v.verify(out,shots_per_address=64,salt='v10_161_windows')
    print(result)
    assert result['status']=='PASS' and result['verified_shots']==94272
    assert result['submission_sha256']==pins['submission_sha256']
    assert result['num_qubits']==405 and result['resources']['angles_toffoli_per_pass']==pins['ccx']
    assert result['toffoli_count']==6245+2*pins['ccx']
    g.safe_dump_json('verify_logs/windows.json',result)
    print('delta vs 148, negative is better',result['score']-255449772.34824422)
