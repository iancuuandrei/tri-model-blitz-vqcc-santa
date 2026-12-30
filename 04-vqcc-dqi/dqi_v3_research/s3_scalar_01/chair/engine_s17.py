# SPDX-License-Identifier: Apache-2.0
"""Shared R09/R10 scalar primitives. Keep all 13 spectator wires pinned."""
from front import *
sys.path.insert(0,str(old(10)/'chair'))
import carry17 as model
if __name__=='__main__':
    import inspect
    for f in (model.make,model.clear,model.scale,model.zero,model.four.initial,model.four.add_product,model.df.triangle):
        print(f.__module__,inspect.getsource(f))
    print('g',model.g.__file__)
