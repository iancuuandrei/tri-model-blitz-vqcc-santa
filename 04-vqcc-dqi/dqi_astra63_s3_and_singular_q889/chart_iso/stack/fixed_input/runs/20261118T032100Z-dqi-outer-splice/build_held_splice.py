# SPDX-License-Identifier: Apache-2.0
"""Compile the existing 889-qubit end-to-end generator with one configurable local substitution."""
from pathlib import Path
import sys

here=Path(__file__).resolve().parent
native=here.parent/'20261118T033800Z-dqi-block-source'
lower=here.parent/'20261117T214100Z-dqi-direct-bezout'/'run_narrow.py'
def option(key,default):
    if key not in sys.argv:return default
    i=sys.argv.index(key);value=sys.argv[i+1];del sys.argv[i:i+2];return value
base=option('--base','joint');kind=option('--variant','default')
profile='--profile' in sys.argv
if profile:sys.argv.remove('--profile')
observe='--observe' in sys.argv
if observe:sys.argv.remove('--observe')
raw_only='--raw-only' in sys.argv
if raw_only:sys.argv.remove('--raw-only')
assert base in ('joint','submitted')
raw=lower.read_text()
at='component.write_text(replace(s,needle,hook));'
assert raw.count(at)==1
line=(f'\n    sys.path.insert(0,{str(native)!r});sys.path.insert(0,{str(here)!r});'
      f'import held_stage_hook;held_stage_hook.install(V7,CE,a.out,{base!r},{profile!r},{kind!r})')
if observe:
    line+='\n    import atexit,held_observable_hook;atexit.register(held_observable_hook.install(V7,CE,a.out))'
raw=raw.replace(at,'hook += '+repr(line)+'\n'+at)
if raw_only:
    marker='if a.profile_gauge:\n    raise SystemExit(subprocess.call('
    assert raw.count(marker)==1
    raw=raw.replace(marker,'if True:\n    raise SystemExit(subprocess.call(')
exec(compile(raw,str(lower),'exec'),dict(__name__='__main__',__file__=str(lower)))
