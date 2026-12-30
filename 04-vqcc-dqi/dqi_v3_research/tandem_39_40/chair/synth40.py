# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import zipfile
s=Path('../../source76')
with zipfile.ZipFile(s/'vendor/dqi_source.zip')as f:
    for p in f.namelist():
        if p.endswith('/fused_crt_synthesis.py'):print(f.read(p).decode())
