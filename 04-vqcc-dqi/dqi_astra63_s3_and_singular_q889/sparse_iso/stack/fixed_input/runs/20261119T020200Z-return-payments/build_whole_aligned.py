# SPDX-License-Identifier: Apache-2.0
"""Apply the selected zero-storage joint tensors to the complete retained 889Q generator."""
from pathlib import Path
import sys
P=Path(__file__).resolve().parent
out=Path(sys.argv[sys.argv.index('--out')+1])
args={}
for name in ('--nodes','--pair-terms'):
    ix=sys.argv.index(name);args[name]=sys.argv[ix+1];del sys.argv[ix:ix+2]
nodes=tuple(map(int,args['--nodes'].split(',')));pair=P/args['--pair-terms']
assert pair.exists()
comp=out/'code/component.py';s=comp.read_text();mark='import confluent_ext as CE';assert s.count(mark)==1
payload='sys.path.insert(0,'+repr(str(P))+')\nfrom aligned_native import patch as _ap\nold_ext=CODE/"confluent_ext.py"\nold_ext.write_text(_ap(old_ext.read_text(),'+repr(nodes)+','+repr(str(pair))+'))\n'
comp.write_text(s.replace(mark,payload+mark))
base=P/'build_symmetric_debt.py';exec(compile(base.read_text(),str(base),'exec'),dict(__name__='__main__',__file__=str(base)))
