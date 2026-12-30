# SPDX-License-Identifier: Apache-2.0
"""Accelerate the exact coupled blockwise covariance contraction on GPU."""
from lm_engine import *
def main():
    os.environ['COUPLED_GPU']='1'
    from recover import run
    for arg in sys.argv[1:]:
        tag,name,kappa=arg.split(',')
        rec=run(tag,name,float(kappa))
        log('finish',name=name,**rec)
        flush()
if __name__=='__main__':
    start()
    try:main()
    finally:finish()
