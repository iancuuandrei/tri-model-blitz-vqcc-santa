# SPDX-License-Identifier: Apache-2.0
"""Numerical cross-check of one-body polishing with the original official math and raw files.
This stage has no kickmix dependency. The complete verifier is exercised separately in qualify.py.
"""
import json,sys
import numpy as np
from pathlib import Path
from chem import N,VERIFIERS
sys.path.insert(0,str(VERIFIERS))
from dfthcsos.scoreinfra.reference import check_fcidump,load_reference,load_fixed_shifts
from dfthcsos.scoreinfra.dfthc_math import symmetric_from_lower,evaluate_dfthc_angle_words

def main():
    report=json.loads(Path('screen.json').read_text())
    ref=load_reference(check_fcidump())
    shifts=load_fixed_shifts()
    S=np.asarray(symmetric_from_lower(shifts['Hsym_lower'],N),np.float64)
    beta=float(shifts['H1_I'])-.5*float(np.trace(S))
    for row in report['records']:
        name=row['name']
        path=name+'_rotate.npz' if name!='guarded' else 'guarded.npz'
        z=np.load(path);w=z['W']
        metrics=evaluate_dfthc_angle_words(z['angle_words'],w,z['H2_I']-w.sum(1),S,beta,ref,
            tree_edges=z['tree_edges'],brot=7,energy_upper=-22140.27335)
        assert abs(metrics['error_2']-row['metrics']['error_2'])<1.e-12
        if name!='guarded':
            assert metrics['error_1']<row['metrics']['error_1']
            assert metrics['error_2']>.02
        row.update(archive=path,metrics=metrics)
        print(name,metrics,flush=True)
    Path('final_screen.json').write_text(json.dumps(report,indent=2,default=float)+'\n')
if __name__=='__main__':main()
