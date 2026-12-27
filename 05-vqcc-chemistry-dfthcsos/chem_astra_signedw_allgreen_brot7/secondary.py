# SPDX-License-Identifier: Apache-2.0
"""Second independent rounding schedule from the same raw continuous chart."""
import quantize
from whiten import Transport
from train import setup,t
def small():
    data=setup()
    # Limit this graph to 10% of the physical GPU.
    t.cuda.set_per_process_memory_fraction(.10)
    return data
if __name__=='__main__':
    quantize.setup=small
    quantize.quantize('long-continuous',[('absolute18','absfull','full','price',.55,.00005)],Transport)
    print('peak',t.cuda.max_memory_reserved(),flush=True)
