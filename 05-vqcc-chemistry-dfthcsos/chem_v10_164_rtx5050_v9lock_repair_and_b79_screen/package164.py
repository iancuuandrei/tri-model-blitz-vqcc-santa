# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import base64, json, zipfile, io, hashlib, py_compile, sys
if sys.platform=='win32':
    from working_set import limit_rss,peak_rss
    limit_rss(202)
tasks={'9_127_45':'9_127_45','12_111_33':'12_111_33_high','15_95_27':'15_95_27_high'}
for name in ['16_79_25','15_79_27','17_79_24','20_63_22']:
    path=Path(f'receipts/{name}.raw.json')
    if path.exists() and json.loads(path.read_text())['e2_mHa']<14.5:tasks[name]=name
files='''LICENSE NOTICE NOTICE101 NOTICE106 moves.cpp lambda_floor_polish.py common.py chemistry.py continuation.py
kernels.py native.py schur_fast.py lm_engine.py coupled.py table.py orientation.py discrete.py topology.py
joint_tree_1body.py onebody_residue.py shared_residue.py v9_lock_repaired.py campaign164.py budget146.py gentle164.py
raw_check.py replay164.py packed164.py inputs.json context.npz raw_replay.json runs/9_127_45.tree.json
trees/T_phys_spectral_bal.npy trees/T167_archived.npy trees/T167_refined.npy trees/T212_refined.npy trees/T212_native.npy'''.split()
files.extend('inputs/'+seed+'.npz' for seed in tasks.values())
data=io.BytesIO()
with zipfile.ZipFile(data,'w') as archive:
    for name in sorted(files):
        b=Path(name).read_bytes()
        if name.endswith('.py'):compile(b,name,'exec')
        archive.writestr(zipfile.ZipInfo(name),b,compress_type=zipfile.ZIP_DEFLATED)
encoded=base64.b64encode(data.getvalue()).decode('ascii')
packed='\n'.join('    b'+repr(encoded[k:k+2048]) for k in range(0,len(encoded),2048))
code=Path('queue164.template').read_text(encoding='utf-8-sig')
code=code.replace('__TASKS__',repr(tasks)).replace('__HASH__',hashlib.sha256(data.getvalue()).hexdigest()).replace('__BUNDLE__',packed)
dst=Path('job_04df_v10_a100_v9lock_repaired_gentle_m24_sub235m.py')
dst.write_text(code,encoding='utf-8',newline='\n')
py_compile.compile(str(dst),doraise=True)
print('py_compile OK',dst,len(code),tasks,peak_rss() if sys.platform=='win32' else '')


