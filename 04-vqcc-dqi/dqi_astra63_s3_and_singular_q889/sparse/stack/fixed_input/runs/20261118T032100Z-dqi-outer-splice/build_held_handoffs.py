# SPDX-License-Identifier: Apache-2.0
"""Build the fully timed original DQI member with five field-mask repayments."""
from pathlib import Path
import sys

entry=Path(__file__).resolve().with_name('build_held_splice.py')
raw=entry.read_text()
negative='--negative-scalar' in sys.argv
if negative:sys.argv.remove('--negative-scalar')
trace='--trace-scalar' in sys.argv
if trace:sys.argv.remove('--trace-scalar')
only_unconditional='--unconditional-scalar' in sys.argv
if only_unconditional:sys.argv.remove('--unconditional-scalar')
marker='\nif observe:\n    line+='
assert raw.count(marker)==1
raw=raw.replace(marker,"\nline+='\\n    import atexit,scalar_events;atexit.register(scalar_events.install(V7,a.out,"+str(negative)+","+str(trace)+","+str(only_unconditional)+"))'"+marker)
exec(compile(raw,str(entry),'exec'),dict(__name__='__main__',__file__=str(entry)))
