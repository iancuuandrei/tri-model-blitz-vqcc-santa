# SPDX-License-Identifier: Apache-2.0
from archive36 import *
with zipfile.ZipFile(LAB/'source76/vendor/dqi_source.zip') as h:
    for n in h.namelist():
        if n.split('/')[-1] in ('quotient_phase84_mask_guard.py','scalar_inverse_phase.py'):
            print(n)
            raw=h.read(n).decode()
            if 'quotient_phase' in n: print(raw[raw.index('def phase_quotients12'):raw.index('def inverse_closed')])
            else: print(raw[raw.index('def phase_inverse_six'):][:1150])
