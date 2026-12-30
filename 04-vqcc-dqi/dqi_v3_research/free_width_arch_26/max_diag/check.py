# SPDX-License-Identifier: Apache-2.0
"""Stream the short Hankel anti-diagonal at the moving quotient lead.

Only the public 17-clock DQI bounded-distance RS port is used. Arithmetic,
simulator and fixture helpers are the Apache-2.0 experiments named in sources().
"""
from pathlib import Path
import hashlib
import json
import sys
from collections import Counter
from functools import cache

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / 'chair'))
import slim as r
from pivot import g, inv_into, xorprod, add, mulTerms
from pivot_scale import norm_on, norm_off
from carry17 import make, clear, mask, scale, cswap, zero, rotate_one
from dual_solver17 import order, pack, equal, ag
import numpy as np


@cache
def stream_terms():
    """Each inverse contribution is u*v times a public 12-bit field constant."""
    basis = g.quad_basis(12)
    out = []
    for h in (0, 6):
        for a,b,v in mulTerms[6]:
            c = g.apply_rows(basis['from_tower'], v << h)
            cols = [g.mul12(c, 1 << j) for j in range(12)]
            out.append((h, g.bits(a), g.bits(b), g.bits(c), tuple(map(g.bits, cols))))
    assert len(out) == 30
    return out


def reverse_scales(s, q, digits, old_inv=None):
    """Multiply first. Pay the dropped digits from their outputs and 1/q.

    The norm tower takes 18 spare bits. The two halves of the inverse
    are consumed ONE rank term at a time, never allocating the 12-bit word.
    """
    t = s.t_count()
    pending = []
    for reg in digits:
        y = s.alloc(12)
        xorprod(s, q, reg, y)
        s.swap(reg, y)
        pending.append((reg, s.hmr(y)))
    n = norm_on(s, q, 12)
    u, finish = inv_into(s, n)
    tower = g.quad_basis(12)
    s.apply_linear(q, tower['to_ops'])
    add(s, q[6:], q[:6])
    for h, il, ir, where, cols in stream_terms():
        a = q[h+il[0]]
        b = u[ir[0]]
        for k in il[1:]: s.cx(q[h+k], a)
        for k in ir[1:]: s.cx(u[k], b)
        p = s.alloc(1)
        s.ccx(a, b, p)
        if old_inv is not None:
            for k in where: s.pay_z(old_inv[k], p)
        for reg, debt in pending:
            for wire, js in zip(reg, cols, strict=True):
                for j in js: s.pay_cz(debt[j], p, wire)
        m = s.hmr(p)
        s.pay_cz(m[0], a, b)
        s.settle(m)
        for k in reversed(ir[1:]): s.cx(u[k], b)
        for k in reversed(il[1:]): s.cx(q[h+k], a)
    add(s, q[6:], q[:6])
    s.apply_linear(q, tower['from_ops'])
    finish()
    norm_off(s, q, n)
    for _, debt in pending: s.settle(debt)
    if old_inv is not None: s.settle(old_inv)
    assert s.t_count()-t == 66 + 42*len(digits)


def lane(s, steps, rows, i, t, triple, reverse, carry):
    """q already sits on a[0], for the first, second AND third digit."""
    k = 17-i
    q = steps[i][0][0]
    digits = [row[k-1] for row in rows]

    def exchange():
        for row in rows:
            if reverse and triple is not None: cswap(s, triple, row[k], row[k+1])
            if t is not None: cswap(s, t, row[k-1], row[k])
            if not reverse and triple is not None: cswap(s, triple, row[k], row[k+1])

    def links():
        if t is not None:
            first = steps[i-1][0][1]
            if triple is not None: s.cx(triple, first[0])
            v, finish = mask(s, t, first)
            for row in rows: xorprod(s, v, row[k], row[k-1])
            finish()
            if triple is not None: s.cx(triple, first[0])
        if triple is not None:
            v, finish = mask(s, triple, steps[i-2][0][1])
            for row in rows: xorprod(s, v, row[k+1], row[k-1])
            finish()

    if reverse:
        exchange()
        reverse_scales(s, q, digits, None if carry is None else carry.pop(i))
        links()
    else:
        links()
        u = make(s, q, False)
        for d in digits: scale(s, q, u, d, True)
        if carry is None: clear(s, q, u, False)
        else: carry[i] = s.hmr(u)
        exchange()


def visit(s, step, rows, j, t, up, reverse, price, z, pending, chain):
    """Same tight_step order as slim, except recurring c[0] inverse signs.

    With chain=False we still share descent -> ascent. With chain=True
    the next descent also pays the previous ascent. Only the final clear
    needs to rebuild the norm. No change to pivot or payload operations.
    """
    a, c, prev = step
    def bill(tag, fn, *args):
        return r.bill(s, price, tag, fn, *args)
    if up:
        bill('out_control', r.mw.end_step, a, c, prev, j, t, True, True)
        bill('den_tail', r.shift.short_tail, a, c, j, t, False)
    u = bill('reciprocal', make, c[0], False)
    if up or (reverse and chain):
        r.base.settle_mask(s, pending.pop(len(c)), u)
    if up: bill('den_head', r.head_den, a, c, j, u, True, t, z)
    bill('payload', r.mw.separate_payload, c, rows, j, u, up, reverse)
    if not up: bill('den_head', r.head_den, a, c, j, u, False, t, z)
    if not up or (chain and not reverse):
        assert len(c) not in pending
        pending[len(c)] = s.hmr(u)
    else:
        bill('reciprocal', clear, c[0], u, False)
    if not up:
        bill('den_tail', r.shift.short_tail, a, c, j, t, False)
        bill('out_control', r.mw.end_step, a, c, prev, j, t, False, True)


def solve(s, w, reverse, carry=None, recycle=True):
    """Set carry to one empty dict shared across both calls for paired mode.

    The default remains a clean drop-in replacement for slim(s, w, reverse).
    """
    initial = s.t_count()
    old = s.hmr_targets.copy(), s.hmr_paid.copy()
    pending = {}
    if carry is not None:
        if reverse:
            assert len(carry) == 17*(1+int(recycle))
            for ids in carry.values():
                for mid in ids:
                    old[0].pop(mid)
                    assert old[1].pop(mid) == 0
            if recycle:
                pending = {k:carry.pop(17+k) for k in range(1,18)}
        else: assert not carry
    def step(entry, j, t, up, z):
        if recycle: visit(s, entry, rows, j, t, up, reverse, price, z, pending, carry is not None)
        else: r.tight_step(s, entry, rows, j, t, up, reverse, price, z)
    rows = [w[36:70:2], w[37:70:2]]
    steps = r.base.arrange(w)
    price = Counter()
    def bill(tag, fn, *args):
        return r.bill(s, price, tag, fn, *args)
    def diag(fn, *args):
        return bill('diagonal', fn, *args)
    bill('prepare_both', r.base.four.initial, w[:36:2], w[1:36:2], False)
    debts = {}
    t = p = None
    r.shift.HOLD = 1
    for i, (a, c, pr) in enumerate(steps):
        j, z, x = s.alloc(1), s.alloc(1), s.alloc(1)
        bill('front', r.select_three, a, c, j, z, x, False)
        if not reverse and i >= 2:
            # There is no overlap between a new triple and t=1.
            # Encode the last-three flag in x only for the duration of the visit.
            s.ccx(p, t, x)
            price['diagonal'] += 1
            debts[i-1]['tag'] = s.hmr(p)
        step(steps[i], j, t, False, z)
        debts[i] = dict(stop=s.hmr(z))
        if not reverse:
            last = None
            if i >= 2:
                last = s.alloc(1)
                s.ccx(t, x, last)
                price['diagonal'] += 1
                s.cx(last, x)
            diag(lane, steps, rows, i, t, last, False, carry)
            if last is not None:
                m = s.hmr(last)
                debts[i]['late'] = m
        if len(c) >= 3: bill('rotation', rotate_one, x, a[2:], True)
        debts[i]['triple'] = s.hmr(x)
        if i and (reverse or i == 16): debts[i]['tag'] = s.hmr(t)
        p, t = t, j
    # The last descent tag is exactly the first ascent tag, even on a stop.
    j = t
    z = s.alloc(1)
    s.cx(j, z)
    x = s.alloc(1)
    tail_debt = None
    keep = None
    for i in range(16, -1, -1):
        a, c, pr = steps[i]
        note = debts.pop(i)
        t = None
        if i:
            if keep is None:
                t = s.alloc(1)
                bill('flags', zero, pr[0], t)
            else:
                t, keep = keep, None
            r.base.settle_mask(s, note.pop('tag'), [t])
        if tail_debt is not None:
            s.pay_cz(tail_debt[0], t, j)
            s.settle(tail_debt)
            tail_debt = None
        r.base.settle_mask(s, note.pop('stop'), [z])
        r.base.settle_mask(s, note.pop('triple'), [x])
        if reverse:
            last = None
            if i >= 2:
                keep = s.alloc(1)
                bill('flags', zero, steps[i-2][0][0], keep)
                last = s.alloc(1)
                s.ccx(t, keep, last)
                price['diagonal'] += 1
            diag(lane, steps, rows, i, t, last, True, carry)
            if last is not None:
                m = s.hmr(last)
                s.pay_cz(m[0], t, keep)
                s.settle(m)
        elif i >= 2:
            tail_debt = note.pop('late')
        assert not note
        if len(c) >= 3: bill('rotation', rotate_one, x, a[2:], False)
        if keep is not None:
            # At a stop, all lower entries vanish. For k>=3 the visit may
            # use j'=j+stop and z'=stop+triple (t*triple=0). Then x=j'z'.
            # k<3 needs its original j; there x was identically zero.
            if len(c) >= 3:
                s.cx(z, j)
                s.cx(x, z)
                m = s.hmr(x)
                s.pay_cz(m[0], j, z)
                s.settle(m)
            else: s.release(x)
        step(steps[i], j, t, True, z)
        if keep is not None:
            x = s.alloc(1)
            if len(c)>=3:
                s.ccx(j, z, x)
                price['diagonal'] += 1
                s.cx(x, z)
                s.cx(z, j)
        zp = xp = None
        if i:
            zp, xp = s.alloc(1), s.alloc(1)
            s.ccx(t, z, zp)
            s.ccx(t, j, xp)
            s.cx(zp, xp)
            price['flags'] += 2
        bill('front', r.select_three, a, c, j, z, x, True)
        j, z, x = t, zp, xp
    assert not debts and tail_debt is None and s.live == 852
    bill('prepare_both', r.base.four.initial, w[:36:2], w[1:36:2], True)
    if carry is not None:
        if not reverse:
            if recycle:
                assert len(pending)==17
                carry.update({17+k:v for k,v in pending.items()})
                pending.clear()
            assert len(carry)==17*(1+int(recycle))
            for mids in carry.values():
                for mid in mids:
                    assert mid >= 0 and mid not in old[0]
                    old[0][mid] = s.hmr_targets[mid]
                    old[1][mid] = 0
        else: assert not carry
    assert not pending
    assert sum(price.values()) == s.t_count()-initial
    assert old == (s.hmr_targets, s.hmr_paid)
    return dict(price)

def solve_gates(s, w, reverse):
    """Clean on each call. Externally identical sign contract to slim."""
    return solve(s, w, reverse)


def paired_gates(s, w, reverse):
    """Call forward and return on the same simulator around a diagonal phase.

    Stored values are HMR record identifiers, never branch controls.
    """
    if not reverse:
        assert not hasattr(s, '_diag26_records')
        s._diag26_records = {}
    result = solve(s, w, reverse, s._diag26_records)
    if reverse:
        assert not s._diag26_records
        del s._diag26_records
    return result


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def sources():
    files = [
        'free_width_arch_26/chair/slim.py', 'free_width_arch_26/receipts/slim.json',
        'free_width_arch_25/chair/triple.py', 'free_width_arch_25/chair/patterns.py',
        'free_width_arch_25/chair/three_scan.py', 'free_width_arch_25/chair/lift.py',
        'free_width_arch_25/chair/opposite.py', 'free_width_arch_25/receipts/further.json',
        'free_width_arch_25/receipts/three_scan.json', 'free_width_arch_25/receipts/inverted.json',
        'free_width_arch_11/max_weave/check.py', 'free_width_arch_10/max_shift/check.py',
        'free_width_arch_10/chair/split17.py', 'free_width_arch_10/chair/carry17.py',
        'free_width_arch_10/chair/dual_solver17.py','free_width_arch_10/chair/full_path.py',
        'free_width_arch_09/chair/dual35.py', 'free_width_arch_04/astra_pivot/check.py',
        'free_width_arch_03/chair/pivot_scale.py','free_width_arch_02/chair/unit.py',
        'free_width_arch_01/chair/pivot.py','s3_chien_s2_council_01/neon_walk/check.py',
    ]
    return {f:digest(LAB/f) for f in files}


def hash_array(x):
    return hashlib.sha256(memoryview(np.ascontiguousarray(x))).hexdigest()


def load_json(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))['VERIFIED']


def spectrum():
    """Exhaust the rank-term identity including the zero-to-zero extension."""
    from projective import mul
    vals = np.arange(4096, dtype=np.int32)
    inp = np.vstack((vals, (37*vals+71) & 4095, (149*vals+193) & 4095))
    inp[1:,0] = 0
    s = g.ExactGateSim(pack(inp), len(vals), 19, 36)
    q, d, f = [list(range(i,i+12)) for i in (0,12,24)]
    reverse_scales(s,q,[d,f])
    equal(s,[q,d,f],np.vstack((vals,mul(vals, inp[1:]))))
    s.check_clean()
    assert s.peak == 55 and s.t_count()==150 and s.hmr_checked_lanes == 4096*s.next_mid
    return dict(elements=4096, rank_terms=len(stream_terms()), T=s.t_count(), extra_Q=s.peak-36,
                signs=s.next_mid, sign_lane_pairs=s.hmr_checked_lanes, failed_values=0, failed_signs=0)


def test_port(src, dst, solver):
    n = len(src)
    w = [list(range(12*i,12*(i+1))) for i in range(71)]
    s = g.ExactGateSim(pack(src.T),n,28,852)
    before = s.v.copy()
    f = solver(s,w,False)
    r.no_scratch(s)
    equal(s,order(w),dst.T)
    mid = s.next_mid
    ops = s.ops.copy()
    a = s.t_count()
    pending = s.hmr_targets.copy(),s.hmr_paid.copy()
    phase = ag.phase_probe(s,852)
    assert (s.hmr_targets,s.hmr_paid)==pending
    after = s.ops.copy()
    b = solver(s,w,True)
    rec = ag.measurement(s,before,phase,ops,mid,n,a,s.t_count()-a,after)
    rec.update(forward_ledger=f, return_ledger=b, input_sha=hash_array(src),
               output_sha=hash_array(dst), pending_at_entry=len(pending[0]),
               phase_ones=phase.bit_count())
    assert rec['peak_Q'] == 880
    assert sum(f.values())==a and sum(b.values())==rec['return_T']
    print('VERIFIED solve', n, a, rec['return_T'], f, b, rec['sign_lane_pairs'], flush=True)
    return rec


def history_counts():
    """Exact recursion order of R25 patterns.histories, independently enumerated."""
    seen = Counter()
    def visit(n, prev3=False, consecutive=False, triples=0):
        seen['total'] += 1
        seen['consecutive'] += int(consecutive)
        seen['triples'] += triples
        seen['max'] = max(seen['max'],triples)
        seen['stop_'+str(n)] += 1
        for k in range(1,min(3,n)+1):
            visit(n-k,k==3,consecutive or (prev3 and k==3),triples+(k==3))
    visit(17)
    assert seen['total']==42762 and seen['consecutive']>0 and seen['max']==5
    return dict(seen)


def patterns():
    nfo = history_counts()
    x, y, info = r.histories(2)
    assert info['patterns']==nfo['total'] and info['triples']==nfo['triples']
    assert info['stops']==list(range(18)) and info['max_triples']==5
    ref = load_json(HERE.parent/'receipts'/'slim.json')['families'][2]['physical']
    assert ref['input_sha']==hash_array(x) and ref['output_sha']==hash_array(y)
    assert ref['forward_T']==ref['return_T']==69384
    assert ref['forward_ledger']==ref['return_ledger'] and ref['forward_ledger']['diagonal']==8060
    # All comparisons on the exact same tag-independent port.
    idx = np.r_[np.arange(0,len(x),41),len(x)-1]
    clean = test_port(x[idx],y[idx],solve_gates)
    assert clean['pending_at_entry']==0
    main = test_port(x,y,paired_gates)
    assert main['pending_at_entry']==408
    return dict(reference=dict(source='free_width_arch_26/receipts/slim.json', T_each=69384,
                               ledger=ref['forward_ledger'], Q=880),
                paired=main, independent_calls_sample=clean, family=info, counts=nfo)


def oriented(expect):
    """Read the fixed R25 D*,P* fixtures, never using them as gate controls."""
    from opposite import inputs
    from triple import examples
    from orientation import gap
    from inverted import read25
    (other,x0,y0,_),(name,x,y,_) = list(inputs(False))
    assert other=='other' and name=='weighted' and len(x)==102400 and len(x0)==1332
    ex,ey = examples()
    assert len(ex)==5
    extra, number = gap(ex[:,:36].T.astype(np.int32))
    assert (extra==3).all()
    fw = read25('further')['examples']
    assert len(fw)==5
    order_hashes = dict(weighted_DP=hash_array(x), weighted_DK=hash_array(y),
                        witnesses_DP=hash_array(ex), witnesses_DK=hash_array(ey))
    metadata = read25('inverted')
    assert order_hashes['weighted_DP'] == metadata['cohorts']['weighted']['hashes']['DP']
    src, dst = np.vstack((x,x0,ex)),np.vstack((y,y0,ey))
    del x, y, x0, y0
    old = read25('three_scan')['physical']
    assert old['input_sha']==hash_array(src) and old['output_sha']==hash_array(dst)
    def linked(s,w,reverse):
        data = paired_gates(s,w,reverse)
        assert data==expect['return_ledger' if reverse else 'forward_ledger']
        return data
    rec = r.all_path(src,dst,None,0,cap=880,solver=linked)
    assert rec['rows']==103737 and rec['peak_Q']==880
    assert rec['parts']['common']==expect['forward_T']
    assert rec['parts']['undo_common']==expect['return_T']
    assert rec['pending_at_entry']==408 and rec['parts']['scan']==0
    return dict(physical=rec, weighted=102400, historical=14, directed=664, other=654,
                new_witnesses=[dict(index=q['index'], weight=q['weight'], max_gap=int(h), jumps=int(j))
                               for q,h,j in zip(fw,extra,number,strict=True)],
                sources_sha256=order_hashes, fixture_sha256=metadata['file_digest'],
                comparison='Same input and output hashes as R25 three_scan. Phase probe only.')


def accounting(data):
    a, b = data['paired']['forward_ledger'],data['paired']['return_ledger']
    old = data['reference']['ledger']
    for k in old.keys()-{'diagonal','flags','reciprocal'}:
        assert a[k]==b[k]==old[k]
    # No static savings are counted unless present in the gate ledger.
    diag = dict(masks=31*12, links=31*2*42, exchanges=31*2*12,
                scales=17*2*42, inverse=17*66)
    f = dict(diag, controls=2*15)
    gret = dict(diag, controls=15+13)
    assert sum(f.values())==a['diagonal'] and sum(gret.values())==b['diagonal']
    before = 2*sum(old.values())
    after = sum(a.values())+sum(b.values())
    diff = {k:2*old[k]-a[k]-b[k] for k in ('diagonal','flags','reciprocal')}
    assert sum(diff.values())==before-after and diff['reciprocal']==51*36
    return dict(diagonal_forward=f, diagonal_return=gret, diagonal_before=2*old['diagonal'],
                diagonal_after=a['diagonal']+b['diagonal'], local_reductions_T=diff,
                solver_roundtrip_before=before, solver_roundtrip_after=after,
                solver_local_drop_T=before-after)


def main():
    q = sources()
    assert q['free_width_arch_26/chair/slim.py']=='90dfd8bcf432a057b7eb6fe3121fd77a4845039f4e41f255ef9a18bbe2d62019'
    micro = spectrum()
    print('VERIFIED phase-only',micro,flush=True)
    pat = patterns()
    bill = accounting(pat)
    print('VERIFIED price',bill,flush=True)
    orient = oriented(pat['paired'])
    total = sum(v['sign_lane_pairs'] for v in [pat['paired'], orient['physical']])
    ver = dict(license='Apache-2.0', sources_sha256=q, accounting=bill,
               patterns=pat, real_and_directed=orient, streaming_primitive=micro,
               paired_rows=42762+103737, paired_sign_lane_pairs=total,
               failures=dict(values=0, phases=0, individual_HMR=0, scratch=0))
    limits = dict(build=False,net_saving=None,new_score=None,official_run=False,upload=False,
                  missing=['jumps longer than three', 'raw preparation', 'dense scan integration'])
    hand = dict(build=False,net_saving=None,license='Apache-2.0',source='check.py',
                paired='paired_gates(s,w,reverse)', clean='solve_gates(s,w,reverse)',
                paired_contract='One simulator. Preserve the 408 HMR IDs from forward to return across the phase.',
                ledger=bill, Q=pat['paired']['peak_Q'], paired_rows=ver['paired_rows'],
                paired_sign_lane_pairs=total, clean_test_rows=pat['independent_calls_sample']['rows'],
                scope='17 fixed clocks, lengths 1/2/3 and every monomial stop. No scan or global score.')
    for name,obj in [('receipt.json',dict(VERIFIED=ver,PROJECTED=limits)),('handoff.json',hand)]:
        (HERE/name).write_text(json.dumps(obj,indent=2,allow_nan=False,ensure_ascii=False)+'\n',encoding='utf-8')
    print('VERIFIED paired',total,bill,'Q',hand['Q'],flush=True)


if __name__ == '__main__':
    main()

