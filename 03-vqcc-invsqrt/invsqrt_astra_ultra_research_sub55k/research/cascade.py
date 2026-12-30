# SPDX-License-Identifier: Apache-2.0
"""Apply Neon R2's source transformations offline, without dynamic code inside the generator."""
from adaptive import *
import ast
def static_patch(z):
    p=BASE/'neon/exp12c_all_task1_breakthroughs.py'
    assert sha(p)=='e0b5f5bc5076410af004f493cdcc273eb58b2276eb100ae033408508816d5806'
    code=p.read_text(encoding='utf-8-sig')
    f={v.name:v for v in ast.parse(code).body if isinstance(v,ast.FunctionDef)}
    helpers='\n\n'.join(ast.get_source_segment(code,f[k]) for k in ('_compute_s_carry','_erase_s_carry'))
    names={}
    dest={'nw_src':z/'vendor/invsqrt_fc_narrow.py','front_src':z/'front.py','folded_src':z/'folded.py'}
    n=0
    def look(v):
        if isinstance(v,ast.Constant):return v.value
        if isinstance(v,ast.Name):return names[v.id]
        if isinstance(v,ast.BinOp) and isinstance(v.op,ast.Add):return look(v.left)+look(v.right)
        raise ValueError(ast.dump(v))
    for st in f['patch_adapt1_combined'].body:
        if not isinstance(st,ast.Assign) or len(st.targets)!=1 or not isinstance(st.targets[0],ast.Name):continue
        k=st.targets[0].id
        if k.startswith(('old_','new_','helper_code')):names[k]=look(st.value)
        if k in dest and isinstance(st.value,ast.Call) and st.value.func.attr=='replace':
            assert st.value.func.value.id==k
            a,b,u=map(look,st.value.args)
            assert u==1
            replace(dest[k],a,b);n+=1
    assert n==11,n
    replace(z/'front.py','def front_start(c):',helpers+'\n\n\ndef front_start(c):')
    replace(z/'branches.py','assert len(keys)==2','assert len(keys)==3')
    replace(z/'branches.py','the two measured overflow flags','the three measured overflow flags')
    # Both overflow outcomes are defined even on the path on which a
    # zero is measured. Their randomized values can be enumerated separately.
def project(name):
    z=combined(name);switch(z);static_patch(z)
    return z
if __name__=='__main__':project(sys.argv[1])
