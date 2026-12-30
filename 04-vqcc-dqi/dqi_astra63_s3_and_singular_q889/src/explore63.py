# SPDX-License-Identifier: Apache-2.0
import ast,sys,itertools
from pathlib import Path
from functools import cache
sys.path.insert(0,'research')
from ranklab import *
from verify_lifts import F12
def table(places):
    src=Path("polarized_gf16_kernels.py").read_text().replace('places5 = (0, 1, 2, 3, None)', 'places5 = '+str(places))
    tree=ast.parse(src)
    need={'_bits','_mul16','_invert_gf2_cols','_solve_gf2_system','gf16_subfield_embedding','_gf16_leaf_tables','gf16_polarized_lift_data'}
    body=[t for t in tree.body if isinstance(t,ast.FunctionDef) and t.name in need or isinstance(t,ast.Assign) and getattr(t.targets[0],'id',None)=='CROSS_GF16_5']
    env=dict(cache=cache,F12=F12)
    exec(compile(ast.Module(body=body,type_ignores=[]),'generated_gf16','exec'),env)
    return env['gf16_polarized_lift_data']()
def exterior(p,q):
    return sum(((q if (p>>i)&1 else 0)^(p if (q>>i)&1 else 0))<<(24*i) for i in range(24))
def proj(T):
    mats=[exterior(p,q) for p,q,w in T]
    coeff=[w for p,q,w in T]
    return len(mats),rank(mats),rank(coeff),rank([X(v for v,w in zip(mats,coeff) if w>>j&1) for j in range(max(coeff).bit_length())])
def stats(t):
    print('g',proj(t['g_cancel']))
    for m in (5,7,9,11,13,15,16):
        T=[(p,q,sum(w[k]<<(12*j) for j,k in enumerate(t['p_labels'][:m]))) for p,q,w in t['u_cancel']]
        print(m,proj(T))
if __name__=="__main__":
    for pts in ((0,1,2,3,None),(0,1,6,7,None),(0,1,8,7,None)):
        print(pts); stats(table(pts))
