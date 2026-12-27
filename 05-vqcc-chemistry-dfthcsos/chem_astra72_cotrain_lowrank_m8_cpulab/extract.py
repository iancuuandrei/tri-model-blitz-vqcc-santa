# SPDX-License-Identifier: Apache-2.0
"""Capture only public numerical kernels from the assigned read-only #60 source."""
from lab import *
import ast,shutil
source=HERE.parent/"chem_astra_v4apex_rtx5050_allgreen"
desired={'apex':'pack unpack proj unit angles words splitmass summary',
    'quantize':'matched one_grid polish_one soften gap_retract rotate absorb_one active_offsets',
    'prune':'chart_gradient','gauge':'gauge','feasible':'tax FixedGap'}
out=['# SPDX-License-Identifier: Apache-2.0','# Copyright 2026 V2-APEX contributors',
     '# CPU extracts from V4-APEX. See NOTICE, source_pins.json and extract.py.',
     'from lab import *','from scipy.optimize import minimize,linear_sum_assignment','import scipy.linalg as la',
     'N=76; I,J=np.tril_indices(N); D=len(I); SC=np.sqrt(1.+(I!=J))','STEP=np.pi/64; AIM=3.914912; BETA=1.e-5']
pins={}
for name,defs in desired.items():
    path=source/(name+'.py');text=path.read_text(encoding="utf-8-sig")
    names=defs.split()
    pins[path.name]=dict(sha256=sha(path),symbols=names)
    body={n.name:n for n in ast.parse(text).body if isinstance(n,(ast.ClassDef,ast.FunctionDef))}
    out.append('# From '+path.name)
    for symbol in names: out.append(ast.get_source_segment(text,body[symbol])+'\n')
Path('cpu60.py').write_text('\n'.join(out),encoding='utf8')
dump('source_pins.json',pins)
for f in ('NOTICE','LICENSE'):shutil.copyfile(source/f,f)