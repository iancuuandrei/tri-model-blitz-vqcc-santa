# SPDX-License-Identifier: Apache-2.0
"""Check completed artifacts and write the handoff receipt. Run in WSL with --cpu."""
import importlib,sys,re
from pathlib import Path
assert '--cpu' in sys.argv
folder=Path.cwd()
py=next(folder.glob('job_04dc*.py'))
m=importlib.import_module(py.stem)
m.imports(m.engine_root(None))
sha=m.sha
digest=sha(py)
s,v,d=[m.json_at(folder/f) for f in ('smoke_results.json','validation.json','discovery_test.json')]
assert all(x['status']=='PASS' and x['script_sha256']==digest for x in (s,v,d))
assert set(s['tasks'])=={'11_127_35','12_111_35'}
assert s['compile']['returncode']==0 and len(s['compile']['exports'])==8
assert not s['torch_imported'] and s['environment']['CUDA_VISIBLE_DEVICES']==''
assert all(x['max_diff']<1e-14 for x in s['fixtures']['gauges'].values())
assert s['fixtures']['terminal_rows']==list(range(1,17))
assert len(v['exact_projection_checks'])==9
assert [len(v['layouts'][k]) for k in m.arm_specs()]==[3,7,7,7,8,8,8,9]
assert max(s['peak_linux_bytes'],s['peak_math_host_bytes'],v['peak_rss_bytes'],d['peak_rss_bytes'])<=240000000
assert s['compile']['peak_children_bytes']<=400000000
assert sha(folder.parent/'chem_v10_a100_overnight'/py.name)==digest
assert sha(s['compile']['command'][-1])==s['compile']['sha256']
assert sha(s['compile']['command'][-3])==s['compile']['source_sha256']
log=Path('smoke.log').read_text()
assert 'Exit status: 0' in log
rows=[];details=[]; records=[]
for name,task in s['tasks'].items():
    source=task['source']
    assert sha(source['path'])==source['sha256']
    r=task['result']
    assert r['status']=='complete' and not r['errors'] and r['max_diff']<1e-14
    assert r['base']['metrics']['passes'] and source['metrics']['passes']
    assert max(source['metrics']['abs_delta_mHa'])<1e-12
    a=source['metrics']
    b=r['base']['metrics']
    arm=r['arms']['H0_3L12']
    c=arm['metrics']
    result='pass' if c['passes'] else 'miss'
    assert all(x['m']==16 and x['L']==12 for x in arm['layout'].values()) and len(arm['layout'])==3
    for label,record in [('base',r['base']),('H0_3L12',arm)]:
        path=Path(record['folder'])
        assert record['stages']==task['restored'][label]['stages']
        best=record['best']
        for stage in record['stages']:
            root=path/stage
            q=m.json_at(root/'metrics.json')
            assert q['sha256']==sha(root/'candidate.npz') and q['script_sha256']==digest
            assert max(q['metrics']['abs_delta_mHa'])<1.e-12
            records.append(q)
            if stage==best:assert q['metrics']==record['metrics']
            if stage in ('basis147','fixed147_0'):
                current=m.load_state(root/'candidate.npz')
                before=m.load_state(path/'basis147'/'candidate.npz')
                assert m.np.array_equal(current[0],before[0]) and m.np.array_equal(current[1],before[1])
                if label=='base':
                    orig=m.load_state(path/'gauge'/'candidate.npz')
                    assert m.np.array_equal(current[0],orig[0])
    rows.append(f"| {name} | {r['max_diff']:.3e} | {a['e1_mHa']:.9f} | {a['e2_mHa']:.9f} | {a['lambda_eff']:.8f} | {b['lambda_eff']:.8f} | {b['e1_mHa']:.8f} | {b['e2_mHa']:.8f} |")
    sweeps=task['details']['H0_3L12']['sweeps']
    details.append(f"| {name} | {sweeps[0]['attempted']} | {sweeps[0]['accepted']} | {arm['best']} | {c['e1_mHa']:.7f} | {c['e2_mHa']:.7f} | {result} |")
assert len(records)==18
maximum=max(max(x['metrics']['abs_delta_mHa']) for x in records)
assert maximum<1e-12
shapes='13_95_33 14_95_29 14_95_31 15_95_27 12_111_33 11_111_39 12_107_34 14_95_30 12_111_35 11_127_33 15_95_29 11_127_35'.split()
price=[]
for name in shapes:
    a=m.estimate(tuple(map(int,name.split('_'))),46.94,m.arm_specs()['H1'])
    flag=', '.join(a['estimates']) or 'table'
    price.append((a['projected_score'],f"| {name} | {a['A']} | {a['H16']} | {a['Q']} | {a['T_nl']} | {a['projected_ccx']:.2f} | {a['projected_score']/1e6:.3f} | {flag} |"))
output=Path('REPORT.md')
script=r'D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_v10_a100_overnight'+'\\'+py.name
report=f"""# TITAN 151 · FeMoCo76o113e · job 04dc

**Linux build and CPU integration smoke passed.** The two real 04c sources passed official chemistry before and after the short fixed-word polish. The reduced three-follower searches missed the chemistry gate on both shapes. No A100 execution, live Drive operation, circuit compilation or score certification was performed. No upload was made.

The drop-in is @{py.name}@. Both local copies have SHA-256 @{digest}@. The existing V9 engine, Python packages, official evaluator and molecular inputs used by 04db are required. No extra queue file is needed. The script embeds all seven C++ source units, exposes eight functions and builds one Linux shared library.

## Coordinator command

Run this one PowerShell command only when ready to enqueue.

@@@powershell
rclone copyto --immutable "{script}" "gdrive:vqcc_chem_colab_v9_sub200m/queue/{py.name}"
@@@

The default invocation is @python3 -u {py.name}@. The script accepts @--backup /content/drive/MyDrive/vqcc_chem_colab_v9_sub200m/checkpoints/7bbe6381f300@. It locates the installed engine at @/content/titan_7bbe6381f300/colab_v9_sub200m@ or accepts @--engine@. It recognizes the two different 04db folder names ending in @sub243m_push@ and @sub243m@ plus 04e, 04d, 04c and 04b. It scans the base filenames used by these jobs on both Drive and the engine's local runs. Older jobs do not always store the precision used for training. All candidates are re-evaluated in FP64 with the official raw FCIDUMP and fixed shifts. Only actual seven-bit arrays, shapes and fixed shifts qualify.

Three concurrent shape subprocesses are the default. Each first disables TF32 before engine initialization and checks again after V9 startup. The local tests set @CUDA_VISIBLE_DEVICES=""@ and OMP, MKL and OpenBLAS thread counts to one. They did not import torch. The two TF32 backend assignments and initialization order were checked statically. CUDA execution and the GPU-only near-miss relock remain untested.

## Chemistry replay

| Shape | Max sign-adjusted vector difference | Source e1 mHa | Source e2 mHa | Source λ_eff | Best fixed λ_eff | Fixed e1 mHa | Fixed e2 mHa |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

The CPU path independently decoded and contracted the Hamiltonian and compared both errors against the unmodified @dfthcsos.scoreinfra.dfthc_math.evaluate_dfthc_angle_words@ on the same serialized W and H2_I. Maximum discrepancy over the 18 stage checkpoints was {maximum:.3e} mHa. The tolerance was strictly below 1e-12 mHa. The raw FCIDUMP SHA-256 was @{s['inputs']['FCIDUMP']}@. All eight address-size tests and every final-bank length from 1 to 16 passed. Exact hashes and replay results are in @smoke_results.json@ and the stage receipts.

| Reduced arm | Bank rows proposed | Rows accepted | Best H0 stage | e1 mHa | e2 mHa | Chemistry |
|---|---:|---:|---|---:|---:|---|
{chr(10).join(details)}

Each H0 trial used all real addresses, all three L12 pairs, shortened placement and coset lists, one bank refresh, three discrete sweeps, a one-body rebuild, a coupled fit and the shortened #147 polish. Both trials enforced m16 on all three followers. The smoke also polished the passing base separately. Its fixed-word candidate is a baseline without followers. A successful smoke only confirms the tested software path. For the smoke, WSL executes the Linux code, ctypes kernels and constrained search. A Windows Python process with a hard working-set ceiling evaluates the large FP64 tensors, derivatives and coefficient refits. Its only transport is local files and pipes. Colab uses the in-process backend.

## Portfolio and persistence

- H0 has three L12 pairs. H1 uses four m20 followers and three L12 pairs. H1_L14 and H1_L13 impose the full-bank or even/odd XOR checks on those four m20 followers.
- H2B3 uses five m20 and three L12 followers. H4full has four m20 and four L12. H5_m18 uses four m18 and four L12. H6 uses a shared five-node chain for four m20 followers and five disjoint L12 pairs. These counts follow the requested portfolio. Several old #144 labels used fewer followers or a mixed first rank.
- A separate 91-row fixture exercised the production matching and label updates for all eight layouts, with a final incomplete bank. See @validation.json@. This test checks algebraic constraints, with no molecular score attached. SciPy warns that the one-thread setting is passed through to HiGHS.
- Every stage writes @candidate.npz@ atomically, then a hash-bearing @metrics.json@. Both are mirrored immediately and checked by hash. Each path includes a source hash, a script hash, an execution mode, an arm and a stage below @V10_job04dc_bank98_mega_sub240m@. Check @passes@ inside the metrics before selecting a candidate. The smoke reconstructed all 18 checkpoints from a local Drive replica, including repair of a deliberately torn local NPZ for each shape. Cloud FUSE behavior has not been measured.
- A second discovery test used the real 04d and 04c versions of 12_111_35. It chose 04d at 19.290220479 mHa over 04c at 19.310566692 mHa. It deduplicated a copy, rejected a torn archive and a six-bit input, and exercised the short 04db folder alias. The smoke itself used the two requested 04c files. Shape selection prefers a passing candidate with the lowest e2. When none passes, a candidate with 20 < e2 ≤ 21 gets a quick fit, V9 relock and fixed-word recovery. A failed rescue is recorded and excluded.

## Ranking projections

These are H1 planning estimates at λ_eff = 46.94. Actual queue order uses each selected base's measured λ_eff. The nine #143 reference rows reproduced the reference Q, fixed Toffoli count, CCX/pass and projected score. A values without a table entry use the nearest A scaled by H16. The m18 arm interpolates between m16 and m20. Actual loader cost needs circuit verification. The supplied 243.73M target is not guaranteed by the H1 layout.

| Shape | A | H16 | Q | Fixed T | CCX/pass | Projected M | Units |
|---|---:|---:|---:|---:|---:|---:|---|
{chr(10).join(line for _,line in sorted(price))}

## Reproduction and resource limits

Run from the forge directory in Ubuntu WSL with access to the local V9 package, the official verifier and Windows Python via interop.

@@@bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TITAN_TF32=0
python3 -m py_compile {py.name}
/usr/bin/time -v python3 -B -u {py.name} --smoke --cpu --shapes 11_127_35,12_111_35
python3 -B validate151.py --cpu
@@@

The discovery fixture runs with @python -B check_discovery151.py --cpu@ in Windows PowerShell. The compiler was {s['compile']['compiler']}. The command used @g++ -O3 -shared -fPIC -std=c++17@. The shared object loaded and all kernel symbols resolved. The build, smoke, full matching fixture and discovery test returned zero.

| Process | Peak RSS bytes | Limit bytes |
|---|---:|---:|
| Linux compilation child maximum | {s['compile']['peak_children_bytes']:,} | 400,000,000 |
| Linux CPU smoke driver | {s['peak_linux_bytes']:,} | 240,000,000 |
| Windows math host | {s['peak_math_host_bytes']:,} | 240,000,000 |
| Linux production matching fixture | {v['peak_rss_bytes']:,} | 240,000,000 |
| Windows discovery fixture | {d['peak_rss_bytes']:,} | 240,000,000 |

Linux peaks use @getrusage@. The enclosing @time -v@ also includes the compiler. Windows uses @GetProcessMemoryInfo@ peak working set and @SetProcessWorkingSetSizeEx@ on the current process only. See @smoke.log@, @validation.log@ and @discovery_test.log@. The job source and ported kernels are Apache-2.0. Original source credits accompany the handoff in @NOTICE@ and @LICENSE@.
"""
output.write_text(report.replace('@',chr(96)),encoding='utf-8',newline='\n')
files=[py,output,Path('smoke_results.json'),Path('validation.json'),Path('discovery_test.json'),Path('smoke.log'),Path('validation.log'),Path('discovery_test.log'),Path('validate151.py'),Path('check_discovery151.py'),Path('report151.py'),Path('LICENSE'),Path('NOTICE')]
Path('SHA256SUMS.txt').write_text(''.join(f"{sha(p)}  {p.name}\n" for p in files),encoding='ascii',newline='\n')
print(digest,len(records),maximum,m.rss())
