# SPDX-License-Identifier: Apache-2.0
"""Capture reproducibility versions without collecting user or machine names."""
from pathlib import Path
from importlib.metadata import version
import sys,platform,subprocess,json
run=lambda *args:subprocess.check_output(args,encoding='utf8').strip().splitlines()[0]
row=dict(python=sys.version.split()[0],platform=platform.system(),machine=platform.machine(),
    libraries={k:version(k) for k in ('numpy','scipy','torch')},cpp=run('g++.exe','--version'),
    gpu=run('nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'),
    omp=1,openblas=1,mkl=1,cublas_workspace=':4096:8',torch_device_fraction=.235)
Path('environment.json').write_text(json.dumps(row,indent=2)+'\n')
print(row)
