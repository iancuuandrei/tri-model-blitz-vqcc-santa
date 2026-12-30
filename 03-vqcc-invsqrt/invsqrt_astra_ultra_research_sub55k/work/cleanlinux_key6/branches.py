# SPDX-License-Identifier: Apache-2.0
# Modified for the December 2026 VQCC inverse square root research release.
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
sys.path.insert(
    0,
    str(
        Path(
            os.environ.get(
                "QHDL_SCRIPTS",
                ROOT.parents[2]
                / "00-alphaevolve-arena/research/sota_repos/manwithacat-tools/scripts",
            )
        )
    ),
)
os.environ["QHDL_INVSQRT_REF_CACHE"] = str(ROOT / "tmp/reference.npz")
import qhdl_bitsim as B


def proof_batch(path, rows, forced):
    start = time.time()
    ops, hdr, xq = B.parse_kmx(path)
    # Specialize the three measured overflow flags, leaving all other
    # outcomes symbolic. Each guarded arithmetic path is checked separately.
    inv=set()
    keep=[]
    chosen=[]
    for o in ops:
        if o.code==B.C_BINV:
            assert o.bit in forced and not keep
            inv.symmetric_difference_update([o.bit])
        elif o.code==B.C_PUSH:
            if o.cond in forced:
                keep.append(bool(forced[o.cond])^(o.cond in inv))
            else:
                if all(t is not False for t in keep):chosen.append(o)
                keep.append(None)
        elif o.code==B.C_POP:
            a=keep.pop()
            if a is None and all(t is not False for t in keep):chosen.append(o)
        elif all(t is not False for t in keep):
            if o.cond in forced:
                assert o.code in (B.C_Z,B.C_CZ,B.C_NEG,B.C_CCZ)
                assert o.cond not in inv
                if not forced[o.cond]:continue
            if o.code==B.C_BST0:assert o.bit not in forced
            chosen.append(o)
    assert not keep and not inv
    ops=chosen
    nq = 1 + max(max(o.q, default=0) for o in ops)
    phase = {B.C_Z, B.C_CZ, B.C_CCZ, B.C_NEG}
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
        # A disjoint, closed controlled-AND interval may pay one
        # component of a sign while the same outcome remains in use.
        # Check both exits before propagating its remaining coefficient.
        indices=uses[b]
        left=indices[0]
        if (len(indices)>3 and indices[1]==left+1 and indices[2]==left+3
                and ops[left].code==B.C_CCX and ops[left+1].code==B.C_CZ
                and ops[left+2].code==B.C_HMR and ops[left+3].code==B.C_PUSH
                and ops[left+4].code==B.C_CZ and ops[left+5].code==B.C_POP
                and indices[3]>left+5):
            groups.append((left,left+6,b))
            left=indices[3]
        right=max(indices)+1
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
    sim = B.BitSim(ops, rows=rows, num_qubits=nq, x_qubits=xq, outcome="zero")
    stats = Counter()
    pending = {}

    def effect(o, s):
        if o.code == B.C_NEG:
            return s.valid
        if o.code == B.C_Z:
            return s.q[o.q[0]]
        if o.code == B.C_CCZ:
            return s.q[o.q[0]] & s.q[o.q[1]] & s.q[o.q[2]]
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
            if forced.get(o.bit,1)==0: pending[o.bit].fill(0)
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
        partial=any(uses[p][-1]>=end for p in parents)
        if partial:
            assert len(parents)==1 and not any(op.code==B.C_BST0 for op in ops[begin:end])
        # NORM can first measure a control within a merged repair interval.
        # Enumerate it too. Inject its outcome at the actual HMR, including
        # its intrinsic sign, without treating it as an earlier sign debt.
        draw_order=[o.bit for o in ops[begin:end] if o.code==B.C_HMR]
        born=set(draw_order) & set(parents)
        assert not born or not partial
        assert all(begin<=created[p]<end for p in born)
        assert all(p in pending and created[p]<begin for p in parents if p not in born)
        local=set(draw_order)-born
        if born:
            stats['nested_controls']+=len(born)
            stats['nested_assignments']+=1<<len(parents)
        assert not local & repairs
        assert all(not uses[k] or max(uses[k])<end for k in local)
        for mask in range(1<<len(parents)):
            s=copy.copy(sim)
            s.q=sim.q.copy()
            s.bits={}
            expected=np.zeros_like(s.sign)
            assigned={par:(mask>>i)&1 for i,par in enumerate(parents)}
            if born:
                # The engine actually measures each selected bit at its site.
                # Phase-only local outcomes stay symbolic via inner below.
                draws=iter(draw_order)
                s._outcome=lambda: s.valid.copy() if assigned.get(next(draws),0) else np.zeros_like(s.valid)
            for i,par in enumerate(parents):
                if par in born:continue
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
                    if o.bit in born:
                        assert i==created[o.bit] and o.bit not in z.bits
                        return
                    inner[o.bit]=z.q[o.q[0]].copy()
                    settle(inner,i,o.bit)
                elif o.code in phase:
                    if o.cond in local:
                        assert o.cond in inner
                        vec=effect(o,z)
                        if z.act is not None:vec=vec & z.act
                        inner[o.cond]^=vec
                        settle(inner,i,o.cond)
                    elif o.cond<0:
                        # Its PUSH mask participates in the enumerated sign.
                        assert z.stack and z.act is not None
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
            if born:assert next(draws,None) is None
            if mask==0:disabled=s.q
            else:assert np.array_equal(s.q,disabled),(begin,end,mask)
            if partial and mask==1:
                pending[parents[0]]^=s.sign
                stats['partial_intervals']+=1
            else:
                assert np.array_equal(expected,s.sign),(begin,end,mask,int(np.bitwise_count(expected^s.sign).sum()))
        if not partial:
            for par in parents:
                if par not in born:del pending[par]
        sim.q=disabled
        sim.pos=end
        stats["local_measurements"]+=len(local)+len(born)
        stats["conditional_intervals"]+=1
        stats["assignments_checked"]+=1<<len(parents)
        stats["largest_group"]=max(stats["largest_group"],len(parents))
    plain(len(ops))
    assert not pending and not sim.stack and sim.x_restored() and sim.scratch_clean()
    assert stats["local_measurements"] + stats["external_measurements"] == len(created)
    report = dict(
        kmx_sha256=sha(path),
        domain=sim.n,
        measurements=len(created),residual_signs=0,input_restored=True,scratch_clean=True,
        **stats,
        result="all measured sign coefficients vanish; all conditioned data intervals rejoin",
        seconds=time.time() - start,
    )
    return report


def proof(path):
    # The simulator retains all 1,000+ classical bit arrays. Cap the live rows.
    start=time.monotonic()
    N=3133452
    coverage=[]
    ops,_,_=B.parse_kmx(path)
    keys=sorted({o.bit for o in ops if o.code==B.C_BINV})
    assert len(keys)==3
    measurements=[o.bit for o in ops if o.code==B.C_HMR]
    assert len(measurements)==len(set(measurements)) and set(keys)<=set(measurements)
    scenarios=[]
    for a in range(1<<len(keys)):
        rep=None
        forced={b:(a>>i)&1 for i,b in enumerate(keys)}
        regions=[]
        for lo in range(1,N+1,393216):
            hi=min(lo+393216,N+1)
            part=proof_batch(path,np.arange(lo,hi,dtype=np.int64),forced)
            assert part['domain']==hi-lo and lo==(1 if not regions else regions[-1][1]+1)
            regions.append([lo,hi-1])
            if rep is None:rep=part
            else:
                assert all(part[k]==v for k,v in rep.items() if k not in ('domain','seconds'))
                rep['domain']+=part['domain']
        assert rep['domain']==N and regions[-1][1]==N
        if not coverage:coverage=regions
        assert coverage==regions
        rep.pop('seconds',None)
        scenarios.append(dict(forced=forced,proof=rep))
    report=dict(kmx_sha256=sha(path),domain=N,measurements=len(measurements),
                residual_signs=0,input_restored=True,scratch_clean=True,
                batches=coverage,scenarios=scenarios,seconds=time.monotonic()-start)
    print(report, flush=True)
    (path.parent / "measurement_proof.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    for s in sys.argv[1:]:
        p = (ROOT / s).resolve()
        assert p.is_relative_to(ROOT)
        proof(p)
