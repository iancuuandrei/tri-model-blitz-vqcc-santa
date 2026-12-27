# SPDX-License-Identifier: Apache-2.0
"""Isolated test of the flag retirement and transformed parent. No source edits."""
from pathlib import Path
from types import SimpleNamespace
import json,csv,ast,difflib,hashlib,functools,operator
from functools import reduce,cache
from operator import xor
def g(x,y):
    v=0
    while y:
        if y&1:v^=x
        x<<=1;y>>=1
        if x&64:x^=67
    return v
def rows(v):return tuple(sum((w>>i&1)<<j for j,w in enumerate(v)) for i in range(len(v)))
def inv(cols):
    n=len(cols);m=[x|1<<(i+n)for i,x in enumerate(rows(cols))]
    for j in range(n):
        k=next(i for i in range(j,n)if m[i]>>j&1);m[j],m[k]=m[k],m[j]
        for i in range(n):
            if j!=i and m[i]>>j&1:m[i]^=m[j]
    return tuple(x>>n for x in m)
def lin(mat,x):return sum(((x&v).bit_count()&1)<<i for i,v in enumerate(mat))
def ev(v,x):return reduce(xor,(w for j,w in enumerate(v)if x>>j&1),0)
def calc(v,x):return reduce(xor,(w for a,b,w in v if (a&x).bit_count()&1 and (b&x).bit_count()&1),0)
def build():
    env=dict(cache=cache,rows_from_columns=rows,invert_binary_columns=inv,apply_linear=lin,F6=SimpleNamespace(mul=g))
    for f,names in [('neon_kernels',('_gf4_mul','_gf4_pow','_complete_invertible_basis','_solve_gf2_system','_build_gf4_group_lift','gf64_lift_data')),('lift64',('plan',))]:
        source=Path('source')/(f+'.py')
        defs=[x for x in ast.parse(source.read_text()).body if isinstance(x,ast.FunctionDef)and x.name in names]
        assert len(defs)==len(names)
        for node in defs:node.body=[x for x in node.body if not isinstance(x,ast.ImportFrom)]
        exec(compile(ast.Module(body=defs,type_ignores=[]),str(source),'exec'),env)
    return env['plan'](),env['gf64_lift_data']()
def run():
    (norm,first,second,nc,lc,m,j),data=build()
    assert [len(norm),len(first),len(second)]==[15,14,15]
    reciprocal=[0]+[next(y for y in range(1,64)if g(x,y)==1)for x in range(1,64)]
    # Check every (A,B,W) independently, stronger than fixing W=inv(norm).
    for x in range(4096):
        a,b=x&63,x>>6
        v=calc(norm,x)^ev(nc,a);assert v&63==g(a,b)
        for w in range(64):
            u=lin(m,v>>6)^ev(lc,a)^calc(first,x|(w<<12))
            z=(ev(lc,b)<<6)^calc(second,b|(w<<6))^u
            assert z==(g(a,w)|(g(b,w)<<6))
    # All source-mask coordinates are unchanged: swap 1 removes A, swap 2 B.
    valid=[d for d in range(64)if not any((g(x,x)^x)==d for x in range(64))]
    for d in valid:
        for x in range(4096):
            a,b=x&63,x>>6
            N=lambda a,b:g(a,a)^g(a,b)^g(d,g(b,b))
            C=N(a,b);w=reciprocal[C]
            y,z=g(a^b,w),g(b,w)
            assert N(y,z)==w and g(a,y)^g(d,g(b,z))==int(x!=0) and g(b,y)^g(a^b,z)==0
    flag=json.load(open('flag.json'))
    assert flag['q']==848 and flag['last_swap']==21793104 and flag['first_touch_HMR']==21827533
    sites=[r for r in csv.DictReader(open('sites.csv')) if flag['last_swap']<int(r['op0'])<=int(r['op1'])<flag['first_touch_HMR']]
    assert [s['id']for s in sites]==['28','29'] and [s['original_T']for s in sites]==['64','190']
    assert [int(r['old_L'])for r in sites]==[877,865]
    # Original E value is also required by the return. Move only its forward measurement.
    name='stack/code/confluent_ext.py';s=(Path('source')/name).read_text()
    out=s
    for old,new in [('else:E=f',"else:rec['mE31']=self.hmr_flag(f)"),("mE31 = ext.hmr_flag(extraction.pop('E'))","mE31 = extraction.pop('mE31')\n        assert extraction.pop('E') is None")]:
        assert s.count(old)==1;out=out.replace(old,new)
    compile(out,name,'exec')
    diff=''.join(difflib.unified_diff(s.splitlines(True),out.splitlines(True),'a/'+name,'b/'+name))
    if b'\r\n' in (Path('source')/name).read_bytes():
        diff=''.join(row if row.startswith(('@@','+++','---'))else row.replace('\n','\r\n')for row in diff.splitlines(True))
    Path('early_flag.diff').write_bytes(diff.encode())
    assert 865-1+12+7+6==889 and 877-1+7+6==889 and 15+19+14+15==63
    ans=dict(already_in_council49=True,sites=[28,29],raw_delta=2,peak=889,lift_products=4096*64,all_delta_inverse_cases=4096*len(valid),place=j,flag=flag)
    Path('retime.json').write_text(json.dumps(ans,indent=2));print(ans)
if __name__=='__main__':run()
