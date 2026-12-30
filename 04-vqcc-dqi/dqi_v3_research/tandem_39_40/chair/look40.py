# SPDX-License-Identifier: Apache-2.0
from r39base import *
import zipfile
with zipfile.ZipFile(src/'vendor/dqi_source.zip') as z:
    for name in z.namelist():
        if name.split('/')[-1] in ('endnode.py','fused_crt_synthesis.py','confluent_ext.py','npclose.py','tower_inverse.py','field_tensor.py'):
            print(name,z.getinfo(name).file_size)
            if name.endswith('endnode.py'):print(z.read(name).decode()[:11300])
