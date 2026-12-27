# SPDX-License-Identifier: Apache-2.0
"""Adapt the original 11-bit strict emitter to dynamic word registers and 10-bit selection."""
from pathlib import Path
s=Path('strict/emit_ref.py').read_text()
s=s[:s.index('def compile_folder(')]
s=s.replace('    b=km.CircuitBuilder()',"""    _,J,B=next(line.split() for line in Path(plan).read_text().splitlines() if line.startswith('words '))
    J,B=int(J),int(B)
    bound=10+J*B
    b=km.CircuitBuilder()""")
s=s.replace('create_quantum_register(11','create_quantum_register(10').replace('create_quantum_register(7','create_quantum_register(B').replace('range(5)','range(J)').replace('<=81','<128-bound').replace('46','bound').replace('11<=','10<=').replace('at most 81','the remaining width')
s=s.replace('    n=len(table); full=(1<<n)-1; regs=c.register_data',"""    J=table.shape[1]
    B=len(c.register_data['word_0']);bound=10+J*B
    n=1024; full=(1<<n)-1; regs=c.register_data
    A=len(table);assert 512<A<=n
    table=np.pad(table,((0,n-A),(0,0)))""")
s=s.replace('range(11)','range(10)').replace('range(11,bound)','range(10,bound)').replace('==7','==B').replace('i//7','i//B').replace('i%7','i%B').replace('=35,','=J*B,').replace('valid_addresses=n','valid_addresses=A,selection_inputs=n').replace('and 35 formal','and J*B formal')
s=s.replace("def prove(c,table):","def prove(c,table,state=None,suffix=None,remember=None):")
s=s.replace("    for line in str(c).splitlines():","""    if state is not None:
        vals,phases,ccx=state[0].copy(),state[1].copy(),state[2]
    for line in (str(c) if suffix is None else suffix).splitlines():""")
s=s.replace("    assert c.operation_statistics().num_toffoli_like==ccx","""    if suffix is None:assert c.operation_statistics().num_toffoli_like==ccx
    if remember is not None:remember.extend([vals,phases,ccx])""")
Path('emitter.py').write_text(s)


