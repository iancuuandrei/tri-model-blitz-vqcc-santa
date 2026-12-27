# SPDX-License-Identifier: Apache-2.0
"""Negative controls for the serialized-oracle checker. No files are modified."""
import sys
from pathlib import Path
import numpy as np
import kickmix as km
from emit import prove

def test(folder):
    folder=Path(folder)
    c=km.Circuit.from_file(folder/'angle_k_0.kmb',format='kmb')
    tt=np.load(folder/'submission.npz')['angle_words'][:,:5]
    print('positive',prove(c,tt))
    lines=str(c).splitlines()
    pos=next(i for i,s in enumerate(lines) if s.startswith('CZ ') and ' if b' in s)
    variants={'lost phase correction':lines[:pos]+lines[pos+1:],
        'nonzero word control, even if canceled':lines+['CX q11 q12','CX q11 q12'],
        'incorrect target delta':lines+['X q11'],
        'dirty workspace':lines+['X q46'],
        'selection change':lines+['X q0']}
    for name,q in variants.items():
        variant=km.Circuit('\n'.join(q))
        try:prove(variant,tt)
        except (AssertionError,ValueError):
            print('correct rejection',name)
        else:raise AssertionError('checker accepted '+name)
if __name__=='__main__':test(sys.argv[1])
