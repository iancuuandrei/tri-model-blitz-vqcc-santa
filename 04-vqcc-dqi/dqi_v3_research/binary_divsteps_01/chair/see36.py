# SPDX-License-Identifier: Apache-2.0
from archive36 import *
with zipfile.ZipFile(LAB/'source76/vendor/dqi_source.zip') as z:
    for name in z.namelist():
        if name.split('/')[-1] in ('nested_norm_inverse.py','last_return_retained_norm.py','gf24_nested_norm.py'):
            print(name)
            lines=z.read(name).decode().splitlines()
            for i,line in enumerate(lines):
                if line.startswith('def '):print(i+1,line)
                if line.startswith('def inverse_twelve_deferred') or line.startswith('def inverse_three'):
                    print('\n'.join(lines[i:i+24]))
