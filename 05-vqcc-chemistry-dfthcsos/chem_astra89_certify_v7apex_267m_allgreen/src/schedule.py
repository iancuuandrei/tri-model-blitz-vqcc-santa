# SPDX-License-Identifier: Apache-2.0
"""Recompute the selected loader circuits from a pinned physical word array."""
import json
from pathlib import Path
import leaders89,followers89,tune89
from table import ends,dbits,mixes,colbasis
ENTRIES=json.loads(Path(__file__).with_name('schedules.json').read_text('utf8'))["B"]
assert [e["k"] for e in ENTRIES]==list(range(15))

def solve(q,k):
    row=ENTRIES[k]
    x,y=ends(q,k)
    assert len(colbasis(mixes(dbits(x^y),16))[0])==row["m"]
    if row["m"]<30:
        return followers89.f.joint(x,y,row["opts"])
    return leaders89.solve(q,k,row["opts"])
def emit(q,k,pairs):
    row=ENTRIES[k]
    if row["m"]<30:raw,st=followers89.emit(q,k,pairs,row["opts"])
    elif row.get("hop") is not None:raw,st=tune89.emit(q,k,pairs,row["opts"],row["hop"])
    else:raw,st=leaders89.emit(q,k,pairs,row["opts"])
    assert st["ccx"]==row["ccx"]
    return raw,st
