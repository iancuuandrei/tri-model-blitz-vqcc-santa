#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Single entry point for the calibrated circuit. No downloaded circuit is accepted."""
import argparse, os
from generator import ROOT,prepare,upstream,emit,check,sha
from oriented import generate
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace',default='reproduction',help='new directory name within this package')
    parser.add_argument('--reuse-source-build',action='store_true',help='reuse this directory’s verified local V155 build')
    opts=parser.parse_args()
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:3])
    dest=(ROOT/opts.workspace).resolve()
    check(dest.is_relative_to(ROOT) and not dest.exists(),'use a fresh directory within the package')
    km=prepare()
    base=ROOT/'build/v155' if opts.reuse_source_build else upstream(dest)
    emit(base,dest/'output',km)
    generate(base,dest/'output',dest/'best',km)
    circuit=dest/'best/output/invsqrt.kmb'
    check(sha(circuit)=='acc44a886394ba289d5e333551f458a53f42348a195d284d63db58b408b3aed7','release digest mismatch')
    print('Calibrated circuit',circuit)
if __name__=='__main__':main()
