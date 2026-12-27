# SPDX-License-Identifier: Apache-2.0
"""Reproduce the design words independently of the gate emitter."""
from functools import lru_cache
import json
import numpy as np
from core import ROOT
from numeric import frontend, main
from h1 import correction


@lru_cache(None)
def config(variant):
    return json.loads((ROOT/'analysis'/('packed.json' if variant=='delta' else 'oriented135.json')).read_text())


def words(x,variant):
    cfg=config(variant)
    if variant=='delta':
        from delta import model
        from affine import from_config
        k,q,_,P=model(x,5)
        h=from_config(cfg['config'])[1]
    else:
        k,q,P=frontend(x)
        h=correction()
    P^=np.array(cfg['codes'])[np.maximum(0,k-7)]
    u=2*P+h[(P>>7)+2048]
    assert u.min()>=-524288 and u.max()<524288
    y,r=main(q,u)
    return k,q,P,u,y,r
