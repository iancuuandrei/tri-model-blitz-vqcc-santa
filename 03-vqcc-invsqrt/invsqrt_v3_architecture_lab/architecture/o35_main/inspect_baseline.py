# SPDX-License-Identifier: Apache-2.0
"""Inspect the exact operation-by-operation and row-by-row cost breakdown of
council58's m=6, F1=5, F2=1 Q35 backend (short_end.make(cfg, high_t=False)).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "council58"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "engine"))
sys.path.insert(0, str(ROOT / "engine" / "vendor"))

import short_end
from centre_odd import core

def main():
    cfg = json.loads((ROOT / "body_select0.json").read_text())
    c, doc = short_end.make(cfg, high_t=False)
    print("=== Summary ===")
    print(json.dumps(doc, indent=2))
    print("\n=== core.plus rows (c.rows) ===")
    for idx, row in enumerate(c.rows):
        tag, tgt, src, cin, nfree, C, fwd_t, rev_t = row
        print(f"{idx:2d}: tag={tag:8s} n={len(tgt):2d} tgt={tgt[0]}..{tgt[-1]} cin={str(cin):4s} "
              f"src_len={sum(x is not None for x in src)} free={nfree} C={C} "
              f"fwd={fwd_t:5.2f} rev={rev_t:5.2f} tot={fwd_t+rev_t:5.2f}")

    # Also inspect HEAD forward and reverse in detail!
    print("\n=== HEAD forward/reverse breakdown ===")
    c2 = short_end.emitter(cfg['cnot'], short_end.prefix)
    # Find BBEG/BEND for HEAD
    head_start = next(i for i, t, _ in c2.tags if t == 'HEAD')
    bm_start = next(i for i, t, _ in c2.tags if t == 'BM')
    head_fwd = c2.ops[head_start:bm_start]
    head_rev = c2.rev(head_fwd)
    print(f"HEAD fwd ops: {len(head_fwd)}, exp T: {c2.toffolis_exp(head_fwd)}")
    print(f"HEAD rev ops: {len(head_rev)}, exp T: {c2.toffolis_exp(head_rev)}")
    print(f"HEAD total: {c2.toffolis_exp(head_fwd) + c2.toffolis_exp(head_rev)}")

    # Print blocks in c2
    print("\n=== Top-level blocks in c2 ===")
    for bid, bops in sorted(c2.blocks.items()):
        # find span in c2.ops
        i0 = next((i for i, o in enumerate(c2.ops) if o == ("BBEG", bid)), None)
        if i0 is None:
            print(f"block {bid:2d}: (nested) rev={c2.toffolis_exp(bops):6.2f}")
            continue
        i1 = next(i for i, o in enumerate(c2.ops) if o == ("BEND", bid))
        ft = c2.toffolis_exp(c2.ops[i0:i1+1])
        rt = c2.toffolis_exp(bops)
        print(f"block {bid:2d}: ops[{i0}:{i1}] fwd={ft:6.2f} rev={rt:6.2f} tot={ft+rt:6.2f}")

    # Breakdown of HEAD forward ops by sub-block (init, frame17, add17, frame16, add16, frame15, add15, w23, add14)
    print("\n=== Detailed HEAD sub-costs (by direct re-emission) ===")
    c3 = core.Tape(35)
    c3.reclaim(range(22, 32))
    r = list(range(23)); v = list(range(23, 29)); src = [core.ONE] + v + [core.ONE]
    from formulae import frame16, frame15, frame14
    from head import init
    from program import via, program
    from reduced import rotate, SPEC
    tables = {17: frame16, 16: frame15, 15: frame14}
    z = c3.alloc()[0]
    reg = r + [z]
    debts = {}
    c3.owed = {15: c3.bit(), 14: c3.bit()}; c3.top_measure = c3.bit(); c3.join_sign = c3.bit()
    c3.tag("HEAD")
    def snap(label, s0):
        print(f"  FWD {label:16s}: {c3.toffolis_exp(c3.ops[s0:]):6.2f} T (free={len(c3.free)} {c3.free})")
        return len(c3.ops)
    s0 = len(c3.ops)
    init(c3, v, reg[1:])
    s0 = snap("init(reg[1:])", s0)
    def frame(p, ins, flip=False):
        a = r[15]
        for x in r[16:]: c3.cx(a, x)
        if flip: c3.x(a)
        via(c3, ins, a, p, r[:3], initial_zero=False)
        for x in r[16:]: c3.cx(a, x)
    for t in (17, 16, 15):
        frame(tables[t], v[::-1][:4] + [z], t == 17)
        s0 = snap(f"frame({t})", s0)
        debts[t] = core.NW.fwd(c3, src, reg[t:], None)
        s0 = snap(f"NW.fwd(reg[{t}:])", s0)
    c3.x(z); frame(program('w23'), v[::-1][:5] + [z]); c3.x(z)
    s0 = snap("frame(w23)", s0)
    for x in r[14:]: c3.xor(x, core.ONE, z)
    debts[14] = core.NW.fwd(c3, src, r[14:], None)
    for x in r[14:]: c3.xor(x, core.ONE, z)
    s0 = snap("NW.fwd(r[14:])", s0)
    print(f"  FWD total = {c3.toffolis_exp(c3.ops)}")

    # Now trace reverse of HEAD
    c3.ops = []
    c3.free_([z])
    def rsnap(label, s0):
        print(f"  REV {label:16s}: {c3.toffolis_exp(c3.ops[s0:]):6.2f} T (free={len(c3.free)} {c3.free})")
        return len(c3.ops)
    s0 = len(c3.ops)
    pivot = r[14]
    c3.x(r[22]); via(c3, v[::-1] + [r[22]], pivot, program('w22'), r[:3], initial_zero=False); c3.x(r[22])
    s0 = rsnap("via(w22)", s0)
    for t in range(14, 18):
        tgt = r[t:]; debt = debts[t]
        c3.flip(tgt)
        core.NW.game_add(c3, src, tgt, None, debt, 3, last_debt=debt.get(len(tgt)-1))
        c3.flip(tgt)
        s0 = rsnap(f"game_add(r[{t}:])", s0)
        g = SPEC[t - 1]
        rotate(c3, v[7 - g[1]:] + [r[22]], pivot, g)
        if t == 17: c3.x(pivot)
        s0 = rsnap(f"rotate({t})", s0)
    q0 = len(c3.ops); init(c3, v, r[1:])
    restore = c3.rev(c3.ops[q0:]); del c3.ops[q0:]; c3.ops.extend(restore)
    s0 = rsnap("rev(init(r[1:]))", s0)
    print(f"  REV total = {c3.toffolis_exp(c3.ops)}")

if __name__ == "__main__":
    main()
