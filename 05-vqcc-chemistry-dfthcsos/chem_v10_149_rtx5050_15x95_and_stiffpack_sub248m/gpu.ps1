# SPDX-License-Identifier: Apache-2.0
param([string]$script='lm149.py')
. "$PSScriptRoot\forge\env.ps1"
$env:PYTHONPATH="$pwd;D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers"
$env:NVIDIA_TF32_OVERRIDE='0'
if ([int](nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) -ne 0){throw 'device in use'}
& $py -u $script
$rc=$LASTEXITCODE
nvidia-smi --query-gpu=timestamp,memory.used --format=csv
exit $rc
