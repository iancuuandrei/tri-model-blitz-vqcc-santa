# SPDX-License-Identifier: Apache-2.0
"""Emit all KMBs from our synthesized plan text, with the final weights."""
from pathlib import Path
import numpy as np
from specialize import specialize
import sys
src,dest,plan,b=sys.argv[1:]
b=int(b)
emitter=specialize(b)
emitter.compile_folder(src,[plan],dest)
negative=Path('strict/negative.py').read_text().replace('from emit import prove','').replace('X q46',f'X q{11+5*b}')
ns={'prove':emitter.prove,'__name__':'faults'}
exec(compile(negative,'strict/negative.py','exec'),ns)
ns['negative'](dest)
