from pathlib import Path
import shutil
from prepare import replace,write
from changes import endnode
import json
p=Path('source_cache.py')
write(p,replace(p.read_text(),"    data={p:p.read_bytes() for p in (root/'controller_work').rglob('*') if p.is_file()}","""    with zipfile.ZipFile(Path(__file__).resolve().parent/'tmp/controller.zip') as z:
        data={root/'controller_work'/k:z.read(k) for k in z.namelist()}"""))
p=Path('polarized_gf16_kernels.py')
s=p.read_text()
a=s.index('CROSS_GF16_5 = (')
s=s[:a]+"""import json
from pathlib import Path
_witness = json.loads(Path(__file__).with_name('witness.json').read_text())
CROSS_GF16_5 = tuple(map(tuple,_witness['cross']))
""" +s[s.index('\n\n@cache',a):]
a=s.index('OUTER2X2_GF4_11 = (')
s=s[:a]+"""OUTER2X2_GF4_11 = tuple(map(tuple,_witness['outer']))
"""+s[s.index('\n\n@cache',a):]
a=s.index('# Verified 154-term')
s=s[:a]+"""def outer_conjugates():
    # Project the four basis-coordinate products onto XY and conjugate(X)*Y.
    terms=[]
    for u,v,w in outer2x2_gf12_terms():
        aa,ab,ba,bb=((w>>(12*i))&4095 for i in range(4))
        d=F12.mul(bb,2048)
        out=(aa^d) | ((ab^ba^bb)<<12) | ((aa^ba^d)<<24) | ((ab^ba)<<36)
        terms.append((u,v,out))
    return terms
"""+s[s.index('\n@cache',a):]
s=replace(s,'swapped = [(v, u, w) for u, v, w in _GF24_CONJ_154_RAW]','swapped = outer_conjugates()')
write(p,s)
import ast
tree=ast.parse(s)
ns=dict(cache=__import__('functools').cache,CROSS_GF16_5=json.loads(Path('witness.json').read_text())['cross'])
exec(compile(ast.Module(body=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name in ('_mul16','_gf16_leaf_tables','_solve_gf2_system','_bits')],type_ignores=[]),'leaf','exec'),ns)
print('Leaf cardinalities',list(map(len,ns['_gf16_leaf_tables']())))
p=Path('changes.py')
s=p.read_text()
s=s.replace('    # R0.',"""    # Keep the first flag over the fresh reciprocal. The padded tail already
    # requires the pre-normalization pivot flag to equal the double-zero test.
    s=replace(s,'        mc0 = hmr_word(b, km.array([c0]))','        Cm = c0  # F8: carry the original decision through the scaling pass.')
    s=replace(s,'        Cm = one(b); self.zx(b, km.array([*v2, *w2]), Cm); b.cz(mc0[0], Cm); b.free(mc0)','        assert Cm == c0')
    # R0.""")
write(p,s)
p=Path('wave3_config.py')
write(p,replace(p.read_text(),'    print("wave3_config V2','    from changes import endnode\n    endnode(folder)\n    print("wave3_config V2'))

