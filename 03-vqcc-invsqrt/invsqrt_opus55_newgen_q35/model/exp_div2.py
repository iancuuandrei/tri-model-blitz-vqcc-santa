import time, sys
import numpy as np
sys.argv = ['x']
exec(open('exp_div.py').read().split("t0 = time.time()")[0])
cfgs = [(-5,-11,-13,-19), (-5,-11,-13,-20), (-4,-11,-13,-20), (-5,-10,-12,-20), (-4,-10,-12,-19), (-5,-12,-14,-19), (-5,-12,-13,-20), (-5,-11,-12,-19)]
for c in cfgs:
    t1 = time.time()
    r = run(*c)
    print(c, {k_: (round(v, 3) if isinstance(v, float) else v) for k_, v in r.items()}, f'{time.time()-t1:.0f}s', flush=True)
