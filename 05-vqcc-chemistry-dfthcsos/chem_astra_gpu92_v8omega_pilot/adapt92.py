# SPDX-License-Identifier: Apache-2.0
"""Select math-only portions of local Apache reference software and pin each source."""
from pathlib import Path
import hashlib,shutil,json
W=Path(__file__).parent.resolve()
S=W.parent
E=S/'chem_astra85_omega_coupled_cotrain'
C=S/'chem_v4_council/council_02'
F=S/'chem_astra87_m32_cptensor_compiler'
pins={}
def read(path):
    pins[path.relative_to(S).as_posix()]=hashlib.sha256(path.read_bytes()).hexdigest()
    return path.read_text(encoding='utf-8-sig')
def part(name,start,end=None,root=E):
    a=read(root/(name+'.py'))
    p=a.index(start)
    return a[p:a.index(end,p+len(start)) if end else None].strip()+'\n'
def put(name,txt):
    (W/(name+'.py')).write_text('# SPDX-License-Identifier: Apache-2.0\n# Modified #92, math and symbolic replay excerpts. See NOTICE and adapt92.py.\n'+txt,encoding='utf8')
for name in ['omega_perm85.cpp','omega_cotrain85.py','bank_solver82.cpp','bank_solver82.py']:
    read(E/name)
    shutil.copyfile(E/name,W/name)
for name in ['NOTICE','NOTICE.78','NOTICE.79','NOTICE.80','NOTICE.85','NOTICE.v5']:
    read(E/name)
    shutil.copyfile(E/name,W/('source85_'+name))
for name in ['planes.dll','hybrid77.dll']:
    pins[(E/name).relative_to(S).as_posix()]=hashlib.sha256((E/name).read_bytes()).hexdigest()
    shutil.copyfile(E/name,W/name)
put('sym26','import numpy as np, json, hashlib\nfrom collections import Counter\n'+part('check','def ones','def linear_extension',C/'c2_nonsep_compiler_astra')+
    part('check','PHYS=', 'def row_partition',C/'c2_nonsep_compiler_astra')+
    part('check','class Circuit:','def score_fit',C/'c2_nonsep_compiler_astra'))
put('sym87',part('m32_cp_compiler','from itertools','LOW32=',F)+part('m32_cp_compiler','def replay(', 'def prove(',F))
put('sym85','''from pathlib import Path
import random, ctypes as ct, numpy as np, ctypes
HERE=Path(__file__).parent
lib=ct.CDLL(str(HERE/'hybrid77.dll'))
'''+part('leaders','def _bits','def _pack192')+part('leaders','def _gf2_nullspace','def _gf2_solve_mat')+
    part('leaders','def _gf2_solve_mat','\ndef ')+part('beam','lib.solve_pairs_beam_l8_gen.argtypes')+
    part('synth','def bits','def fixture')+part('synth','def call_planes','def active_input')+
    part('synth','def bilinear','def verify(')+part('fusion80','def decompose')+
    part('trace80','def state','def record'))
put('weights92','''# Copyright 2026 V2-APEX contributors, changes #82, #85, #92
from physics import *
from scipy.optimize import minimize
import bank_solver82 as bank
step=STEP
sc=SC
support=splitmass
def tensor(u,w):
    return (w.transpose(0,2,1)@proj(u).reshape(*w.shape[:2],-1)).reshape(-1,D)
'''+part('refit82','def exact_refit','def target')+
    part('recover82','class FixedGap','def recover')+
    part('chain82','def free_one','def stable').replace("    assert np.array_equal((q>>6)^((q>>5)&1),GA[:N,np.arange(75)%5])","")+
    part('accept82','def accept')+part('structured82','def propose','def polish(x').replace('    from accept82 import accept','').replace('    use=sg>head_gain','    if anchor:sg.fill(-np.inf)\n    use=sg>head_gain'))
put('lsb92','import numpy as np\nfrom bank_solver82 import null as gf2_null\nMSB_COLS=[6*i+j for i in range(5) for j in (3,4,5)]\n'+part('v8_plsb_splitL_patch','def build_cross_lsb_rref','def low_checks_matrix',C/'c2_splitL_plsb_neon'))
(W/'source_pins.json').write_text(json.dumps(pins,indent=2)+'\n')

