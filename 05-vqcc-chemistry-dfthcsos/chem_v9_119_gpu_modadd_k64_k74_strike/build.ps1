# SPDX-License-Identifier: Apache-2.0
. .\env.ps1
g++ -O3 -march=native -std=c++17 -shared -static -o local111.dll arrange.cpp moves111.cpp
if ($LASTEXITCODE) {throw 'one-body build failed'}
g++ -O3 -march=native -std=c++17 -shared -static -o trellis96.dll trellis96.cpp
if ($LASTEXITCODE) {throw 'trellis build failed'}
