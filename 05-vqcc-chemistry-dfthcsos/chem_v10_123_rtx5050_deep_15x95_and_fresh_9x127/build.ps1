# SPDX-License-Identifier: Apache-2.0
. "$PSScriptRoot\env.ps1"
foreach($task in @('moves.dll moves.cpp','trellis96.dll trellis96.cpp','local111.dll moves111.cpp arrange.cpp prefix.cpp')){
 $options=$task.Split(' ')
 & g++ -O3 -std=c++17 -shared -static -o @options
 if($LASTEXITCODE){throw "Native build failed for $task"}
}
