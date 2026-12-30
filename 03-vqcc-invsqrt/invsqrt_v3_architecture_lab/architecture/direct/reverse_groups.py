"""Inverse of the grouped integer map. Its only inputs are D and d.
The forward trace is kept by the test only and never passed to the inverse.
"""
from columns import columns, KW
from design import HERE, N, np, inputx, cubic, solve, json

def inverse(D, d, groups):
    # The displacement is always odd. Its final sign correction is thus
    # already encoded in D. Recover the 18 signed decisions, then the slope.
    history = ((1 << 18) - 1 - D - (1 - (D & 1))) >> 1
    assert np.all((history >= 0) & (history < 1 << 18))
    ell = 2 * (history >> 11) - 127
    slope = (d << 4) + ((3 * ell + 2) >> 2)
    s6 = (2 * (history >> 12) - 63) << 12
    third = 2 * cubic(s6, d, 5, 2)
    # First seven linear increments are divisible by 32. The rounded
    # quadratic changes telescope to round(3 ell^2/4). ell is odd.
    low = (-((3 * ell * ell + 1) >> 2) - third) & 15
    for bit in range(11):
        t = 10 - bit
        v = (slope + (1 << (t - 1))) >> t if t else slope
        low = (low - (2 * ((history >> bit) & 1) - 1) * (v & 15)) & 15
    r = low - ((D & 1) << 4)
    restored = [r]
    saved = []
    for j in range(-12, 6):
        w = j + 17
        z = history >> (j + 12)
        neg = 1 - (z & 1)
        sign = 1 - 2 * neg
        if j < -1:
            t = -j - 2
            inc = (slope + (1 << (t - 1))) >> t if t else slope
            digit = (r + sign * inc) & ((1 << w) - 1)
        else:
            m = 2 * (z >> 1) + 1 - (1 << (5 - j))
            shift = max(0, 2 * j)
            A = m if j == -1 else 4*m
            B = 2*m + sign if j == -1 else 8*m + 3*sign
            h = sign * third if j == 0 else np.zeros_like(r)
            pos = shift
            digit = r & ((1 << pos) - 1)
            carry = np.zeros_like(r)
            internal = []
            for size in groups[5-j]:
                mask = (1 << size) - 1
                frame = mask * neg
                col = ((r >> pos) & mask) ^ frame
                col += ((d << (j+6)) >> pos) & mask
                col += (A >> (pos-shift)) & mask
                col += (B >> (pos-shift)) & mask
                col += (h >> pos) & mask
                col += carry
                digit |= ((col & mask) ^ frame) << pos
                carry = col >> size
                pos += size
                if pos < w: internal.append(carry)
            assert pos == w
            saved.append(internal)
        # Reattach the old sign, which was retained as the next bit of D.
        r = digit - (neg << w)
        restored.append(r)
    assert np.all((r & 63) == 0)
    return r >> 6, restored[::-1], [c for group in reversed(saved) for c in group]

def validate(limit=N):
    plan = next(v for v in json.loads((HERE/'adaptive.json').read_text()) if v['limit'] == 6)
    groups = plan['groups']
    for i in range(0, limit, 32768):
        x = np.arange(i+1, min(i+32768, limit)+1, dtype=np.int64)
        _, _, _, d, g = inputx(x)
        D, states, carries, _, _ = columns(g, d, trace=True, width_group=groups)
        ref, wrap = solve(g, d, **KW)
        assert np.array_equal(ref,D) and not wrap.any()
        got, back, reverse_carries = inverse(D,d,groups)
        assert np.array_equal(got,g)
        assert len(back)==19 and len(states)==18 and np.array_equal(back[0],g<<6)
        assert all(np.array_equal(a,b) for a,(b,_) in zip(back[1:],states))
        assert len(carries)==len(reverse_carries)==sum(len(row)-1 for row in groups)
        assert all(np.array_equal(a,b) for a,(b,_) in zip(reverse_carries,carries))
    result=dict(inputs=limit,groups=groups,inverse_inputs=['D','d'],states_checked_per_x=len(back),
                handoffs_checked_per_x=len(carries),quotient_errors=0,restoration_errors=0,
                state_disagreements=0,carry_disagreements=0,scope='Integer map only. No gate cost inferred.')
    if limit==N:
        (HERE/'return_domain.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result,flush=True)
if __name__=='__main__':validate()

