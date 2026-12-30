# SPDX-License-Identifier: Apache-2.0
. "$PSScriptRoot\env.ps1"
& .\launch.ps1 gpuF expand.py @('F1,best,1,all20,12361,6500,1','F2,best,2,mix,12362,6500,1','F3,best,3,mix,12363,6200,1','F4,best,4,mix,12364,5600,1','F5,best,5,mix,12365,5600,1','F6,best,6,mix,12366,4600,0','F7,best,7,mix,12367,4200,0','F8,best,8,mix,12368,3600,0','F9,best,9,mix,12369,3400,0','F10,best,10,mix,12370,3200,0','F11,best,11,mix,12371,3000,0')
