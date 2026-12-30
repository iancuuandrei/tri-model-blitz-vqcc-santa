# SPDX-License-Identifier: Apache-2.0
. "$PSScriptRoot\env94.ps1"
& $py -B checksum94.py
if($LASTEXITCODE -ne 0){throw 'Checksum failure'}
& $py -B pins94.py
if($LASTEXITCODE -ne 0){throw 'Input drift'}
& $py -B -u verify94.py
if($LASTEXITCODE -ne 0){throw 'Proof failure'}
& $py -B -c "from receipt92 import *; checkenv(); r=table(HERE/'best_submission.npz',(ref.load_reference(ref.check_fcidump()),ref.load_fixed_shifts())); saved=json.loads((HERE/'independent_best.json').read_text()); assert r['sha256']==saved['sha256'] and r['official']==saved['official'] and r['passes'];print('Raw replay matched',r['official'],r['process'])"
if($LASTEXITCODE -ne 0){throw 'Raw replay failed'}

