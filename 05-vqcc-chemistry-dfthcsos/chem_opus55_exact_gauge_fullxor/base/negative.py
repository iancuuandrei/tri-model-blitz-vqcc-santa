# SPDX-License-Identifier: Apache-2.0
"""Negative controls exercise the checker on in-memory circuits only."""
from pathlib import Path
import numpy as np
import json,sys
import kickmix as km
from emit import prove

def negative(folder):
    folder=Path(folder)
    words=np.load(folder/'submission.npz')['angle_words']
    circuit=km.Circuit.from_file(folder/'angle_k_0.kmb',format='kmb')
    expected=words[:,:5]
    prove(circuit,expected)
    text=str(circuit)
    # A target-to-target CX before the loader is invisible on all-zero words.
    # An uncorrected classical NEG changes one independent phase coefficient.
    lines=text.splitlines()
    start=next(i for i,s in enumerate(lines) if s and s.split()[0] not in ('REGISTER','APPEND_TO_REGISTER'))
    cases={'dirty_word':lines[:start]+['CX q12 q11']+lines[start:],
      'cancelled_word_control':lines[:start]+['CX q12 q11','CX q12 q11']+lines[start:],
      'address':lines+['X q0'],'ancilla':lines+['X q46'],'phase':lines+['NEG if b0'],
      'constant_error':lines+['X q11']}
    result={}
    for name,bad in cases.items():
        mutated=km.Circuit('\n'.join(bad))
        try:prove(mutated,expected)
        except AssertionError:result[name]='rejected'
        else:raise AssertionError(name)
    print(result)
    Path(str(folder)+'.negative.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':negative(sys.argv[1])
