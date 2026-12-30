# SPDX-License-Identifier: Apache-2.0
"""Make a compact trainer bundle. No model checkpoints or raw integrals."""
import hashlib,zipfile,os
from pathlib import Path
os.chdir(Path(__file__).parent)
names=['LICENSE','NOTICE','V8_CP_INTEGRATION_SPEC.md','v8_cp_plugin.py','m32_cp_compiler.py',
       'cp_solver.py','kernels.cpp','kernels.dll','build.py','recover.py','test_training.py','train_test.json','operator_checks.json']
files={n:Path(n).read_bytes() for n in names}
files['SHA256SUMS.txt']=''.join(hashlib.sha256(v).hexdigest()+'  '+n+'\n' for n,v in files.items()).encode()
with zipfile.ZipFile('v8_cp_plugin.zip','w') as archive:
    for name,data in files.items():
        info=zipfile.ZipInfo(name,date_time=(2026,12,27,0,0,0))
        archive.writestr(info,data,compress_type=zipfile.ZIP_DEFLATED)
with zipfile.ZipFile('v8_cp_plugin.zip','r') as archive:
    assert archive.testzip() is None
    assert {k:archive.read(k) for k in archive.namelist()}==files
print(len(files),'trainer files',hashlib.sha256(Path('v8_cp_plugin.zip').read_bytes()).hexdigest())
