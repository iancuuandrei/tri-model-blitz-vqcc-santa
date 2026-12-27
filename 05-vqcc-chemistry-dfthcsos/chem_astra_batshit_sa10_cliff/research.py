# SPDX-License-Identifier: Apache-2.0
"""Optional full shape study after retrain.py, separate from the final circuit build."""
from retrain import run
if __name__=='__main__':
    run('bounds.py')
    run('witness.py')
    run('grid.py')
    run('ranked.py')
    run('launch.py')
    run('sweep.py')
    run('joint.py')
    run('toptrain.py')
    run('wider.py')
    run('cone.py','r2b474c210')
    run('wide_diagnostics.py','r3b316c139_s2')
    run('allchecks.py')

