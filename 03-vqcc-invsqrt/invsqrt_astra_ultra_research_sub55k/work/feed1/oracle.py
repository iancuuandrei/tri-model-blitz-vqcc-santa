# SPDX-License-Identifier: Apache-2.0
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
    from feedback import value
    k,q,P,D,_=adjust_pre_div2(x)
    u=value(q,D)
    assert u.min()>=-524288 and u.max()<524288
    y,r=main(q,u)
    return k,q,P,u,y,r
