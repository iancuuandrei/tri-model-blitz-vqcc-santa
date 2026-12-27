# SPDX-License-Identifier: Apache-2.0
"""Run the numerical gates as each CUDA job finishes. Linux certification is separate."""
import time,os
from pathlib import Path
from gate import make
def ready(file):
    start=time.monotonic()
    while not Path(file+'.json').is_file():
        if time.monotonic()-start>1800:raise RuntimeError('No result for '+file)
        time.sleep(8)
if __name__=='__main__':
    ready('seed9')
    make('seed9','nine')
    ready('seed8')
    make('seed8','eight')
    from extend import extend
    extend('seed8','wide137',137)
    r=make('wide137','wide')
    if r['guarded'] and r['error_2']<.0193:
        extend('seed8','wide133',133)
        make('wide133','medium')
    ready('seed7')
    make('seed7','seven')
