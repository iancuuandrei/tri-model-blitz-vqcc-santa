# SPDX-License-Identifier: Apache-2.0
"""Rerun an instrumented compiler once its upstream one-time patches are installed."""
import os,sys
from pathlib import Path
here=Path(__file__).resolve().parent
s=here/'stack'
p=s/'code/component.py'
data=p.read_text()
# These edits have already been applied to the files in the local staging tree.
skip=('old_ext.write_text(_ap(', 'import symmetric_debts;symmetric_debts.fix(', 'terminal_guard.patch(')
assert all(data.count(x)==1 for x in skip)
data='\n'.join(x for x in data.splitlines() if not x.startswith(skip))+'\n'
sys.argv=[str(p),'--src',str(s/'conf_build'),'--official',str(here.parents[1]/'data/official'),'--out',str(s),'fullnp']
exec(compile(data,str(p),'exec'),dict(__name__='__main__',__file__=str(p)))
