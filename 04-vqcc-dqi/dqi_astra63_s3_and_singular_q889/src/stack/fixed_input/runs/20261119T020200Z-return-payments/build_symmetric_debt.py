# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import sys
P=Path(__file__).resolve().parent;out=Path(sys.argv[sys.argv.index('--out')+1]);negative='--negative-origin' in sys.argv
if negative:sys.argv.remove('--negative-origin')
c=out/'code/component.py';s=c.read_text();st='import confluent_ext as CE';assert s.count(st)==1;s=s.replace(st,f'sys.path.insert(0,{str(P)!r})\nimport symmetric_debts;symmetric_debts.fix(CODE/"endnode.py",{str(negative)})\n'+st);c.write_text(s)
entry=P/'build_carry.py';exec(compile(entry.read_text(),str(entry),'exec'),dict(__name__='__main__',__file__=str(entry)))
