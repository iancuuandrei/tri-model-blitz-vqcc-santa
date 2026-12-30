# SPDX-License-Identifier: Apache-2.0
"""Shared helpers for the joint DQI update. Prior studies are read-only."""
from pathlib import Path
import sys
HERE3=Path(__file__).resolve().parent
R2=HERE3.parent/'free_width_arch_02'
sys.path.insert(0,str(R2/'chair'))
from base import *
from sweep import push,pop_step,unpack,join,degree_code
from blocks import tri
def receipt(tag):
    return read(R2/'receipts'/(tag+'.json'))
def budget3(q=889,goal=300):
    b=entry_budget(q,goal)
    return b['DN_exclusive_T']-b['left_T']-28392-4284
def whole3(T,q=889):
    return score(q,entry_budget(q)['left_T']+28392+4284+COST+S3+T)
def canonical_bytes(X):
    return X.T.astype('<u2').tobytes()
