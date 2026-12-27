#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
"""Independent process for post-training archive checks, never used for training."""
from train_council4_apex import (HERE, Raw, SHAPES, N, layout, readback, digest, savejson, ref, dm)
import hashlib
import json
from pathlib import Path
import numpy as np

def verify(raw, folder):
    original=json.loads((folder/"dfthc_math.json").read_text())
    path=folder/original["archive"]
    receipt=readback(raw,path)
    assert receipt["archive_sha256"]==original["archive_sha256"]
    assert original["passes_chemistry"]==receipt["passes_chemistry"]==(path.name=="submission.npz")
    delta={k:abs(float(a)-original["official"][k]) for k,a in receipt["official"].items()}
    assert max(delta.values())<2.e-9,delta
    with np.load(path,allow_pickle=False) as data:
        w=data["W"]
        q=data["angle_words"]
        e=data["tree_edges"]
    assert len(e)==75 and not np.any(q>127)
    r,b,c=w.shape
    tie,labels,inc,p=layout(r)
    ids=np.argsort(tie.ravel(),kind="stable")
    _,first=np.unique(tie.ravel()[ids],return_index=True)
    unique=q[N:][ids[first]]
    assert np.array_equal(q[N:],unique[tie.ravel()])
    assert np.array_equal(e,np.load((folder.parent/folder.name.split("_DC")[0])/"tree_edges.npy",allow_pickle=False))
    if (folder/"reservations.npz").exists():
        with np.load(folder/"reservations.npz",allow_pickle=False) as d:
            assert np.array_equal(labels,d["labels"])
            assert np.array_equal(unique%d["stride"],d["residue"])
    result=dict(receipt=receipt,absolute_differences=delta,distinct_labels=len(labels),
                pairs=p,tree_unchanged=True,expanded_rows_match=True)
    print(folder.name,path.name,result,flush=True)
    return result

def check_centered_penalty():
    """The clipped reference must differentiate only the active columns."""
    rng=np.random.default_rng(42)
    w=rng.normal(size=(11,127,37))*.005
    w[:,:,:18]=abs(w[:,:,:18])
    direction=rng.normal(size=w.shape)*.001
    def objective(x):
        a=np.sqrt(x*x+1.e-8)
        l=a.sum(1)-1.e-4*x.shape[1]
        s=x.sum(1)
        diff=l*l-s*s
        g=l[:,None,:]*x/a-s[:,None,:]
        return .5*np.maximum(diff,0.).sum(),g,g*(diff>0.)[:,None,:],(diff<0.).sum()
    _,g,actual,inactive=objective(w)
    fd=(objective(w+1.e-5*direction)[0]-objective(w-1.e-5*direction)[0])/2.e-5
    assert abs(np.sum(actual*direction)-fd)<1.e-7
    savejson(HERE/"centered_derivative.json",dict(inactive_columns=int(inactive),
             finite_difference=fd,active_gradient=np.sum(actual*direction),unclipped_gradient=np.sum(g*direction)))

def main():
    check_centered_penalty()
    raw=Raw()
    verified={}
    for path in sorted((HERE/"runs").glob("*/dfthc_math.json")):
        verified[path.parent.name]=verify(raw,path.parent)
    for path in (HERE/"runs").glob("*/submission.npz"):
        assert path.parent.name in verified
    for path in (HERE/"runs").glob("*/report.json"):
        rec=json.loads(path.read_text())
        if rec["status"]=="continuous_gate":
            assert rec["continuous"]["e_c_mHa"]>14.5
            assert not (path.parent/"submission.npz").exists()
        else:
            assert path.parent.name in verified
    assert verified
    sections=HERE/"provenance"
    receipt=json.loads((sections/"source_receipt.json").read_text())
    for name,value in receipt["sections"].items():
        assert digest(sections/name)==value
    assert digest(sections/"bootstrap.py")==receipt["bootstrap_sha256"]
    assert b"\n".join((sections/k).read_bytes() for k in sorted(receipt["sections"]))==(sections/"primary.py").read_bytes()
    assert digest(sections/"primary.py")==receipt["assembled_sha256"]
    savejson(HERE/"readback.json",verified)

if __name__=="__main__":
    main()

