# SPDX-License-Identifier: Apache-2.0
"""Retain upstream attribution in NOTICE. Extract only the local math and trace routines."""
from working_set import limit_rss
limit_rss(1038)
import ast,json,hashlib
from pathlib import Path
D=Path(__file__).parent
P83=D.parent/'chem_astra_v7apex_rtx5050_allgreen'
P93=D.parent/'chem_astra_gpu93_disjoint_even_and_unpinned_v8'
P95=D.parent/'chem_astra_gpu95_beta_cliff_and_plsb_sweetspot'
C3=D.parent/'chem_v4_council/council_03/c3_compiler_gap_astra'
origin={}
def extract(f,names):
    origin[str(f)]=hashlib.sha256(f.read_bytes()).hexdigest()
    code=f.read_text(encoding='utf-8-sig')
    entries={t.name:ast.get_source_segment(code,t) for t in ast.parse(code).body if isinstance(t,(ast.ClassDef,ast.FunctionDef)) and t.name in names.split()}
    return '\n'.join(entries[n] for n in names.split())+'\n'
def write(name,s):
    (D/name).write_text('# SPDX-License-Identifier: Apache-2.0\n# Modified by Astra 96. Extracted math and symbolic functions. See NOTICE.\n'+s,encoding='utf-8')
write('transition.py','from grouped import *\n'+extract(P83/'transition.py','labels derivatives'))
write('axis96.py','from physics import *\nfrom grouped import y_of\n'+extract(P83/'parallel_fit.py','adjust')+extract(P83/'offset_fit.py','target'))
write('joint_core96.py','from weights94 import *\n'+extract(P95/'recover94.py','accept'))
write('fit96.py','from weights94 import *\nfrom receipt92 import cpu_info\n'+extract(P95/'recover94.py','store fit')+extract(P95/'scale94.py','Copies'))
write('hybrid96.py','''import numpy as np,ctypes as ct,io
from pathlib import Path
HERE=Path(__file__).parent
import bank_solver82 as bank
import sym26 as n26
import itertools
from scipy.optimize import linear_sum_assignment,milp,LinearConstraint,Bounds
'''+extract(P93/'codes92.py','ptr masks pack localproof')+extract(P93/'prep93.py','schedule conditional bounds local_finish local_perm')+extract(P93/'coset93.py','combos'))
write('schedule96.py','''from working_set import limit_rss,peak_rss
limit_rss(1038)
import sys,os,gzip,json,hashlib,time,itertools
from pathlib import Path
import numpy as np
import groups94 as f,columns93 as col,sym85,sym87
import leader,cache89
from orientation import controls,frame
D=Path(__file__).parent.resolve()
'''+extract(P95/'compile94.py','sha verify')+extract(P95/'leader94.py','planes leaderemit')+extract(P95/'compile95.py','total')+extract(P95/'proof95.py','emit_leader'))
code=extract(C3/'check.py','order_pairs highbase lift rref_kernel vals extension projected timer prefix b1cache anf flin compiler gauged emit38 low_group finish_low emit47pair axes b4cache cubic_terminal b0_tuned hunt4')
code=code.replace("opts=json.loads((REF/'schedules.json').read_text())['B'][k]['opts']","opts=[0,frontseed]").replace('def b4cache(seed=143,omit=0,k=4,perm=(0,1,2,3)):','def b4cache(seed=143,omit=0,k=4,perm=(0,1,2,3),frontseed=89,join=0):').replace('gg[2],fan,12,seed','gg[2],fan,{22:12,20:8}[len(ix)],seed').replace('g,fan,12,seed','g,fan,{22:12,20:8}[len(ix)],seed')
code=code.replace('f.front(X,fan,0,opts[1],gg)','f.front(X,fan,join,opts[1],gg)')
write('council96.py','''import time,os,json,random,itertools,math
from pathlib import Path
import numpy as np
import leader as l
import cache89, follower93 as f
from gates77 import InvolutionBuilder
from columns93 import pack,unpack,bits,xor,mixes,colbasis,gd,dbits,ends
from leader import _add as add, _solve as solve, _span as span, _lookup as lookup, _gf2_nullspace as null
from itertools import combinations
START=time.monotonic()
A=1473
HOPS={}
aw=None
'''+code)
(D/'excerpts96.json').write_text(json.dumps(origin,indent=2)+'\n')

