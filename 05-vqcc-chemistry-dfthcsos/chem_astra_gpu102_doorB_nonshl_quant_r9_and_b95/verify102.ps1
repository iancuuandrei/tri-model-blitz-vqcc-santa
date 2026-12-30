# SPDX-License-Identifier: Apache-2.0
. "$PSScriptRoot\env94.ps1"
& $py -B manifest102.py --check
if($LASTEXITCODE){throw 'Manifest mismatch'}
& $py -B audit102.py --check
if($LASTEXITCODE){throw 'Raw replay mismatch'}
& python -B schema102.py
if($LASTEXITCODE){throw 'Discovery validation failed'}
& $py -B manifest102.py --check
if($LASTEXITCODE){throw 'Verification changed the file set'}
