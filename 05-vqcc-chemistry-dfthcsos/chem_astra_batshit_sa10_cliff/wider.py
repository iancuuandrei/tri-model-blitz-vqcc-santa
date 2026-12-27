# SPDX-License-Identifier: Apache-2.0
"""Ablate group count under the same 948-direction budget."""
from launch import *
def wider():
    for r,b,c,steps in [(3,316,139,8700),(6,158,70,6500),(4,237,105,6600),(9,105,46,6000),(2,474,210,7400)]:
        path=f'r{r}b{b}c{c}'
        if not Path(path+'.npz').exists():run(r,b,c,steps,442+r)
if __name__=='__main__':
    print(t.__version__,t.cuda.get_device_name(),flush=True)
    wider()

