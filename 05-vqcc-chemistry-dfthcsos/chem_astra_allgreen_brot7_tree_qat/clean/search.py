# SPDX-License-Identifier: Apache-2.0
"""Finish the raw-Hamiltonian search. Only receives products of this local run."""
from consensus import fit
from polish import optimize
from progressive import *
import gc

def clean():
    gc.collect()
    t.cuda.empty_cache()

def run():
    t.manual_seed(6841);t.use_deterministic_algorithms(True)
    for src,name,rounds,price in [('full45','edit45',8,6.6e-6),('full48','edit48',8,6.6e-6)]:
        print('polish',src,flush=True)
        optimize(src,name,rounds,price)
        clean()
    # Relaxation control, without any mixed sign regularization.
    optimize('edit45','free45',4,0.)
    clean()
    for src,tree,name,adjust,boost in [('long45','relative','ad45',.14,.30),('long48','two_only','ad48',.05,.12)]:
        e=fit(src,tree,name,adjust,boost)
        clean()
        if e<.030:optimize(name,'edit'+name,5,6.6e-6)
        clean()
    print('GPU peak',t.cuda.max_memory_reserved(),flush=True)
if __name__=='__main__':run()
