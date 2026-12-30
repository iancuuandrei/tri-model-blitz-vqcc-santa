# SPDX-License-Identifier: Apache-2.0
from archive36 import *
with zipfile.ZipFile(LAB/'source76/vendor/dqi_source.zip') as z:
    for name in z.namelist():
        if name.split('/')[-1] in ('fused_crt_synthesis.py','quotient_phase84_mask_guard.py','last_return_retained_norm.py'):
            print(name)
            lines=z.read(name).decode().splitlines()
            for i,line in enumerate(lines):
                if line.startswith('def '):print(i+1,line)
                if line.startswith(('def emit_closing','def emit_prefix','def inverse_closed','def inverse_twelve_keep')):
                    print('\n'.join(lines[i:i+33]))
