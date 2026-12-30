# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
src=Path('comp')
s=(src/'compile144.py').read_text()
s=s[:s.index('import leader,')]+'''import columns93
from verify143 import serialize_ops
rss144.refresh()
def sel10(raw):
    # q10 was the always-zero high address bit. It becomes clean workspace q45.
    # Classical measurement indices stay fixed. All public words shift down one.
    def wire(i):
        if i==10:return 45
        if 11<=i<=45:return i-1
        return i
    _,ops=decode_kmb(raw)
    def remap(op):
        tag,*a=op
        if tag in ('X','CX','CCX'):return (tag,*map(wire,a))
        assert tag in ('HMR','NEG','Z','CZ','CCZ')
        return (tag,*map(wire,a[:-1]),a[-1])
    return serialize_ops([remap(op) for op in ops],j=5,ns=10)
def race(x,y,k):
    if len(x)<=1024:
        assert len(x)==1020
        # Extend only for synthesis to give the high basis full rank.
        x=np.concatenate((x,x[12:32]))
        y=np.concatenate((y,y[12:32]))
    return new.compile_best_v143_loader(x,y,n_gl11=0,seed=143+17*k,prefix_budget=2800000)
'''+s[s.index('def compile_one'):]
s=s.replace('        nq,ops=decode_kmb(raw)','        if len(x)<=1024:raw=sel10(raw)\n        nq,ops=decode_kmb(raw)')
s=s[:s.index(" attempt('143'")]+""" attempt('143',lambda:race(x,y,k))
 if not options and len(x)>1024:
    attempt('140',lambda:old.compile_best_b95_loader(x,y,n_gl11=0,seed=140+17*k,n_subspaces=12,nseeds_plane=8))
"""+s[s.index(' assert options,races'):]
s=s.replace('V144-FAM','V146-FAM').replace('144-B','146-B')
(src/'compile146.py').write_text('# Adapted for #146. SPDX-License-Identifier: Apache-2.0\n'+s)
s=(src/'official144.py').read_text().replace("result['num_qubits']==405","result['num_qubits']==raw['resources']['Q']").replace('259119820.09587416','255829990.81').replace('Modified for #144','Modified for #146')
(src/'official146.py').write_text(s)
s=(src/'faults144.py').read_text().replace('# Eleven selection bits. Wires 46..55 hold the ten partial conjunctions.',"ns=(len(words)-1).bit_length()").replace('range(11)','range(ns)').replace('range(2,11)','range(2,ns)').replace("'CX q55 q0'","f'CX q{45+ns-1} q0'").replace("'Z q55'","f'Z q{45+ns-1}'")
(src/'faults146.py').write_text('# Adapted for #146. SPDX-License-Identifier: Apache-2.0\n'+s)

