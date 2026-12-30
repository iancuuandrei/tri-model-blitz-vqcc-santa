# SPDX-License-Identifier: Apache-2.0
# Modified for the December 2026 VQCC inverse square root research release.
"""Reproduce the design words independently of the gate emitter."""
from functools import lru_cache
import json
import numpy as np
from core import ROOT
from numeric import frontend, main
from folded import correction


@lru_cache(None)
def config(variant):
    assert variant=='root'
    from angles import fit
    return fit()


def words(x,variant):
    cfg=config(variant)
    from exception import adjust_pre_div2
    k,q,P,_,_=adjust_pre_div2(x)
    h=correction()
    u=2*P+h[(P>>7)+2048]
    assert u.min()>=-524288 and u.max()<524288
    from idle import adjusted
    y,r=adjusted(q,u,k)
    return k,q,P,u,y,r
