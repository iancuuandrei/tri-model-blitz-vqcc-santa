# SPDX-License-Identifier: Apache-2.0
"""Development-only assembler. The generated job does not read this folder."""
import ast, hashlib, json
from pathlib import Path
here=Path(__file__).resolve().parent
src=here.parent
bank=next(src.glob('chem_v10_144_*'))
pol=next(src.glob('chem_v10_147_*'))
prices=next(src.glob('chem_v10_143_*'))/'price_table_v143.json'
job=here/'job_04dc_v10_a100_bank98_mega_sub240m.py'
def extract(module,*names,base=bank):
    text=(base/(module+'.py')).read_text(encoding='utf-8-sig')
    rows={node.name:ast.get_source_segment(text,node) for node in ast.parse(text).body if isinstance(node,ast.FunctionDef)}
    return '\n\n'.join(rows[name] for name in names)
def read(name):return (here/name).read_text(encoding='utf-8-sig')
def generate():
    data=json.loads(prices.read_bytes())
    units={int(a):{k.removesuffix('_car5'):v['exp'] for k,v in row.items()} for a,row in data['entries'].items()}
    assert len(units)==5
    header=read('header.in').replace('@@prices',repr(units)).replace('@@hash',hashlib.sha256(prices.read_bytes()).hexdigest())
    cpp='\n'.join('// '+name+' from #144, adapted for Linux by #151\n'+(bank/name).read_text().replace('__declspec(dllexport) ','') for name in ['bank98.cpp','coset93.cpp','price98.cpp','soft144.cpp','tags144.cpp','quad96.cpp','pair96.cpp'])
    cpp=cpp.replace('v[20],p[20]','v[25],p[25]')
    code=[header,"CPP = r'''\n"+cpp+"\n'''",read('base.in'),
          extract('bank_solver82','null','output_basis','signed','pack5','unpack5','physical'),
          extract('orientation','frame'),extract('codes','lookup','parity'),
          extract('chain','basis').replace('rank(','integer_rank('),
          extract('grouped','bestblock','prices1'),
          extract('bank98','joint_blocks').split('    # Two distinct row sets')[0]+'    return after,len(change),total',
          extract('polish147','polish',base=pol).replace('def polish(', 'def polish147(').replace("print('basis',eps,sol.nit,.25*(abs(X).sum(1)**2).sum(),flush=True)",""),
          extract('improve98','soften_order').replace("lib=ct.CDLL(str(Path(__file__).with_name('price98.dll')))","lib=LIB").replace("    logh=","    steps=cfg.get('steps',steps)\n    logh=").replace('best[0]/first','best[0]/max(first,1e-100)').replace("    assert np.array_equal(splitmass(e)[perm],splitmass(e[perm]))",""),
          read('physics.in'),read('banks.in'),read('run.in')]
    job.write_text('\n\n'.join(x.rstrip() for x in code)+'\n',encoding='utf-8',newline='\n')
    print(job.name,job.stat().st_size)
if __name__=='__main__':generate()

