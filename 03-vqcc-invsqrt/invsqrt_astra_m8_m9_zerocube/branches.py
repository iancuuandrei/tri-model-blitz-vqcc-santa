# SPDX-License-Identifier: Apache-2.0
"""Structural measurement proof using the unmodified qhdl BitSim on each side of each repair.

Checks every assignment of the independent external HMR bits controlling
each interval. A BIT_STORE0 may cancel a lower carry repair after a longer
one produced it. Local measurement outcomes may change phase only, and the
coefficient of each is checked for every external assignment.
"""

import json, sys, copy, os, time
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np
from build import ROOT, sha

# Adapted for this emitter's folder layout and local qhdl installation.
sys.path.insert(0,str(ROOT/"vendor"))
os.environ["QHDL_INVSQRT_REF_CACHE"] = str(ROOT / "tmp/reference.npz")
import qhdl_bitsim as B


def batch(path,rows):
    start = time.time()
    ops, hdr, xq = B.parse_kmx(path)
    nq = 1 + max(max(o.q, default=0) for o in ops)
    phase = {B.C_Z, B.C_CZ, B.C_NEG}
    data = {B.C_X, B.C_CX, B.C_CCX, B.C_CSWAP, B.C_SWAP}
    uses = defaultdict(list)
    created = {}
    repairs = set()
    for i, o in enumerate(ops):
        assert o.code in phase | data | {B.C_PUSH, B.C_POP, B.C_HMR, B.C_ZPOW, B.C_BST0}, (i, o.text)
        if o.code == B.C_HMR:
            assert o.bit not in created and o.cond < 0
            created[o.bit] = i
        if o.code==B.C_BST0:
            assert o.cond>=0 and o.bit in created and o.cond!=o.bit
            uses[o.bit].append(i)
            repairs.add(o.bit)
        if o.cond >= 0:
            assert o.cond in created and o.code != B.C_ZPOW
            uses[o.cond].append(i)
            if o.code in data or o.code in (B.C_PUSH,B.C_BST0):
                repairs.add(o.cond)
    groups = []
    for b in sorted(repairs):
        left, right = min(uses[b]), max(uses[b]) + 1
        if ops[right - 1].code == B.C_PUSH:
            assert ops[right].code in phase and ops[right + 1].code == B.C_POP
            right += 2
        groups.append((left, right, b))
    groups.sort()
    merged=[]
    for a,b,key in groups:
        if merged and a<merged[-1][1]:
            merged[-1][1]=max(b,merged[-1][1])
            merged[-1][2].append(key)
        else:
            merged.append([a,b,[key]])
    sim = B.BitSim(ops, rows=rows,num_qubits=nq, x_qubits=xq, outcome="zero")
    stats = Counter()
    pending = {}

    def effect(o, s):
        if o.code == B.C_NEG:
            return s.valid
        if o.code == B.C_Z:
            return s.q[o.q[0]]
        assert o.code == B.C_CZ
        return s.q[o.q[0]] & s.q[o.q[1]]

    def settle(ledger, idx, b):
        if not uses[b] or idx == uses[b][-1]:
            vec = ledger.pop(b)
            assert not np.any(vec), (idx, b, np.bitwise_count(vec).sum())

    def observe(i, s):
        o = ops[i]
        if o.code == B.C_HMR:
            pending[o.bit] = s.q[o.q[0]].copy()
            stats["external_measurements"] += 1
            settle(pending, i, o.bit)
        elif o.code in phase:
            if o.cond < 0:
                # The last wrap is an unconditional CZ on the two scale bits.
                # This contribution is included in the independent angle proof.
                stats["fixed_phase_operations"] += 1
                return
            pending[o.cond] ^= effect(o, s)
            settle(pending, i, o.cond)
        else:
            assert o.code in data | {B.C_ZPOW} and o.cond < 0, (i, o.text)

    def plain(end):
        assert sim.pos <= end
        snap = [i for i in range(sim.pos, end) if ops[i].code not in data or ops[i].cond >= 0]
        sim.run(stop=end, snaps=snap, on_snap=observe)

    for begin,end,parents in merged:
        plain(begin)
        assert all(p in pending and created[p]<begin and uses[p][-1]<end for p in parents)
        local={o.bit for o in ops[begin:end] if o.code==B.C_HMR}
        assert not local & repairs
        assert all(not uses[k] or max(uses[k])<end for k in local)
        for mask in range(1<<len(parents)):
            s=copy.copy(sim)
            s.q=sim.q.copy()
            s.bits={}
            expected=np.zeros_like(s.sign)
            for i,par in enumerate(parents):
                yes=mask>>i&1
                s.bits[par]=s.valid.copy() if yes else np.zeros_like(s.valid)
                if yes:expected^=pending[par]
            s.stack=[]
            s.sign=np.zeros_like(sim.sign)
            inner={}
            def inspect(i,z):
                o=ops[i]
                if o.code==B.C_HMR:
                    assert not z.stack and o.cond<0
                    inner[o.bit]=z.q[o.q[0]].copy()
                    settle(inner,i,o.bit)
                elif o.code in phase:
                    if o.cond in local:
                        assert o.cond in inner
                        vec=effect(o,z)
                        if z.act is not None:vec=vec & z.act
                        inner[o.cond]^=vec
                        settle(inner,i,o.cond)
                    else:
                        assert o.cond in parents
                elif o.code==B.C_PUSH:
                    assert o.cond in parents
                elif o.code==B.C_POP:
                    assert z.stack
                elif o.code==B.C_BST0:
                    assert o.cond in parents and o.bit in parents
                else:
                    assert o.code in data and (o.cond<0 or o.cond in parents)
            s.run(stop=end,snaps=list(range(begin,end)),on_snap=inspect)
            assert not s.stack and not inner
            if mask==0:disabled=s.q
            else:assert np.array_equal(s.q,disabled),(begin,end,mask)
            assert np.array_equal(expected,s.sign),(begin,end,mask,int(np.bitwise_count(expected^s.sign).sum()))
        for par in parents:del pending[par]
        sim.q=disabled
        sim.pos=end
        stats["local_measurements"]+=len(local)
        stats["conditional_intervals"]+=1
        stats["assignments_checked"]+=1<<len(parents)
        stats["largest_group"]=max(stats["largest_group"],len(parents))
    plain(len(ops))
    assert not pending and not sim.stack and sim.x_restored() and sim.scratch_clean()
    assert stats["local_measurements"] + stats["external_measurements"] == len(created)
    report = dict(
        kmx_sha256=sha(path),
        domain=sim.n,
        measurements=len(created),
        **stats,
        result="all measured sign coefficients vanish; all conditioned data intervals rejoin",
        seconds=time.time() - start,
    )
    return report

def proof(path):
    parts=[batch(path,np.arange(i,min(3133453,i+800000),dtype=np.int64)) for i in range(1,3133453,800000)]
    report=parts[0].copy()
    for r in parts:
        assert all(r[k]==report[k] for k in r if k not in ("domain","seconds"))
    report.update(domain=sum(r["domain"] for r in parts),seconds=sum(r["seconds"] for r in parts),chunks=[r["domain"] for r in parts],residual_sign_coefficients=0)
    print(report, flush=True)
    (path.parent / "measurement_proof.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    for s in sys.argv[1:]:
        p = (ROOT / s).resolve()
        assert p.is_relative_to(ROOT)
        proof(p)
