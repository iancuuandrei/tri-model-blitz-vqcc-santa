# SPDX-License-Identifier: Apache-2.0
"""Structural measurement proof using the unmodified qhdl BitSim on each side of each repair.

Only accepted grammar: fresh HMR outcomes, unconditioned reversible gates and rotations,
linear phase debts, disjoint classically controlled repair intervals whose internal HMRs
are consumed locally. Unknown opcodes, overlapping controls and escaping outcomes fail.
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


def proof(path,rows):
    start = time.time()
    ops, hdr, xq = B.parse_kmx(path)
    nq = 1 + max(max(o.q, default=0) for o in ops)
    phase = {B.C_Z, B.C_CZ, B.C_NEG}
    data = {B.C_X, B.C_CX, B.C_CCX, B.C_CSWAP, B.C_SWAP}
    uses = defaultdict(list)
    created = {}
    repairs = set()
    for i, o in enumerate(ops):
        assert o.code in phase | data | {B.C_PUSH, B.C_POP, B.C_HMR, B.C_ZPOW}, (i, o.text)
        if o.code == B.C_HMR:
            assert o.bit not in created and o.cond < 0
            created[o.bit] = i
        if o.cond >= 0:
            assert o.cond in created and o.code != B.C_ZPOW
            uses[o.cond].append(i)
            if o.code in data or o.code == B.C_PUSH:
                repairs.add(o.cond)
    groups = []
    for b in sorted(repairs):
        left, right = min(uses[b]), max(uses[b]) + 1
        if ops[right - 1].code == B.C_PUSH:
            assert ops[right].code in phase and ops[right + 1].code == B.C_POP
            right += 2
        groups.append((left, right, b))
    groups.sort()
    sim = B.BitSim(ops, rows=rows, num_qubits=nq, x_qubits=xq, outcome="zero")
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

    for begin, end, par in groups:
        plain(begin)
        assert par in pending and created[par] < begin
        local = {o.bit for o in ops[begin:end] if o.code == B.C_HMR}
        assert not local & repairs
        assert all(not uses[k] or max(uses[k]) < end for k in local)
        for enabled in (False, True):
            s = copy.copy(sim)
            s.q = sim.q.copy()
            s.bits = {par: (s.valid.copy() if enabled else np.zeros_like(s.valid))}
            s.stack = []
            s.sign = np.zeros_like(sim.sign)
            inner = {}

            def inspect(i, z):
                o = ops[i]
                if o.code == B.C_HMR:
                    assert not z.stack
                    inner[o.bit] = z.q[o.q[0]].copy()
                    settle(inner, i, o.bit)
                elif o.code in phase:
                    if o.cond == par:
                        assert not z.stack
                    else:
                        assert o.cond in local
                        if z.act is None or enabled:
                            inner[o.cond] ^= effect(o, z)
                        settle(inner, i, o.cond)
                elif o.code == B.C_PUSH:
                    assert o.cond == par and not z.stack
                elif o.code == B.C_POP:
                    assert o.cond < 0 and len(z.stack) == 1
                else:
                    assert o.code in data and o.cond in (-1, par) and not z.stack, (i, o.text)

            s.run(stop=end, snaps=list(range(begin, end)), on_snap=inspect)
            assert not s.stack and not inner
            if enabled:
                assert np.array_equal(s.q, disabled), (begin, end, par)
                pending[par] ^= s.sign
                settle(pending, uses[par][-1], par)
            else:
                assert not np.any(s.sign)
                disabled = s.q
        sim.q = disabled
        sim.pos = end
        stats["local_measurements"] += len(local)
        stats["conditional_intervals"] += 1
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


if __name__ == "__main__":
    for s in sys.argv[1:]:
        p = Path(s).resolve()
        results=[]
        for start in range(1,3133453,262144):
            rows=np.arange(start,min(start+262144,3133453),dtype=np.int64)
            result=proof(p,rows)
            results.append(result)
            print(int(rows[0]),int(rows[-1]),result,flush=True)
        assert sum(r['domain'] for r in results)==3133452
        (p.parent/'measurement_proof.json').write_text(json.dumps(results,indent=2))
