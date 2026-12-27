# SPDX-License-Identifier: Apache-2.0
"""Strike 4: Hoist k = 0, 1, 2 e-terms of SeqEnd PA (x = 0) into hoist_block4 (-168 T, 0 Q).

Algebraic identity (verified bit-for-bit across random syndromes in GF(2^12)):
  In SeqEnd.PA (x = 0), the k = 0, 1, 2 e-updates on (S66, S67) before F1 scaling by lam are:
    S67 ^= c_pa * (m'_0 + Nm(0) * S66)
  where:
    m'_0  = xB1(0) * a0 + kap(1) * sqrt(a1)                        (already live in T at Step 3 of hoist_block4!)
    Nm(0) = k1*sk0*sqrt(p1) + k1*sqrt(p0) + k0*xB1(0) + m'_0 * p0  (already live in p1w at Step 3 of hoist_block4!)
    c_pa  = sqrt(pi[3]) / (kap(0) * kap(1)) = 1470 in GF(2^12)!

Because F1 scales both S66 and S67 linearly by lam, applying this self-inverse update to raw
(S66, S67) inside hoist_block4 (fwd + ret: +84 T) lets PA.forward and PA.reverse skip the
first three e-term products (k = 0, 1, 2, fwd + ret: -252 T).
Net saving: -168 T at Q = 889, 0 extra qubits, 0 extra failure modes!
"""
import kickmix as km
from tower_inverse import rows_from_columns

F = km.GF2Field(12)
DELTA = 2048


def _sqrt(x):
    return F.pow(x, 2048) if x else 0


def _kappa(i):
    t = 2 * i
    return DELTA ^ F.mul(t, t) ^ t


def compute_c_pa(slot_node):
    from endnode import pass_constants
    _, pi, _ = pass_constants(slot_node, True)
    k0, k1 = _kappa(0), _kappa(1)
    c_pa = F.mul(_sqrt(pi[3]), F.invert(F.mul(k0, F.mul(k1, k1))))
    assert c_pa == 1470, c_pa
    return c_pa


def install(V7, CE, inst, counts=None):
    """Patch SeqEnd.PA to skip k = 0, 1, 2 e-terms and patch hoist_block4 to apply
    S67 ^= c_pa * (m'_0 + Nm(0) * S66) at Step 3 when T = m'_0 and p1w = Nm(0) are live!
    """
    import endnode as EN
    c_pa = compute_c_pa(CE.SLOT_NODE)
    R_c = rows_from_columns([F.mul(c_pa, 1 << j) for j in range(12)])
    R_ci = rows_from_columns([F.mul(F.invert(c_pa), 1 << j) for j in range(12)])

    # 1. Patch Pass.forward and Pass.reverse to skip e-terms for k < 3 when at_zero=True
    def pa_forward(self, b, heads, n, d, e):
        skip = 3 if self.at_zero else 0
        for k, head in enumerate(heads):
            hh, mh = self.halves(head)
            if k >= skip:
                fwd, inv = self.rows[k]
                EN.lin(b, head, fwd)
                EN.xor_product(b, mh, n, e)
                EN.lin(b, head, inv)
            EN.xor_product(b, hh, n, d)
            if self.kap[k] != 1:
                EN.lin(b, d, self.kr[k][0])
            n, d = d, n
        return n, d, e

    def pa_reverse(self, b, heads, n, d, e):
        skip = 3 if self.at_zero else 0
        for k in reversed(range(len(heads))):
            head = heads[k]
            n, d = d, n
            if self.kap[k] != 1:
                EN.lin(b, d, self.kr[k][1])
            hh, mh = self.halves(head)
            EN.xor_product(b, hh, n, d)
            if k >= skip:
                fwd, inv = self.rows[k]
                EN.lin(b, head, fwd)
                EN.xor_product(b, mh, n, e)
                EN.lin(b, head, inv)
        return n, d, e

    EN.Pass.forward = pa_forward
    EN.Pass.reverse = pa_reverse

    # 2. Wrap V7.emit_key_prefix and V7.emit_key_closing to expose raw (S66, S67) to ext
    ext = inst['ext']
    ext._pa_raw = None

    orig_prefix = V7.emit_key_prefix
    orig_closing = V7.emit_key_closing

    def wrapped_prefix(builder, syndromes, *args, **kwargs):
        ext._pa_raw = (syndromes[66], syndromes[67])
        try:
            return orig_prefix(builder, syndromes, *args, **kwargs)
        finally:
            ext._pa_raw = None

    def wrapped_closing(builder, record, *args, **kwargs):
        syn = record['syndromes']
        ext._pa_raw = (syn[66], syn[67])
        try:
            return orig_closing(builder, record, *args, **kwargs)
        finally:
            ext._pa_raw = None

    V7.emit_key_prefix = wrapped_prefix
    V7.emit_key_closing = wrapped_closing

    # 3. Patch Ext.hoist_block4 cleanly via source injection at Step 3!
    import inspect, textwrap
    src = textwrap.dedent(inspect.getsource(CE.Ext.hoist_block4))
    anchor = "viewB(0, True); make_T(0); shareB(0); inplace0(True); drop_T(0); viewB(0, False)"
    assert src.count(anchor) == 1
    replacement = (
        "viewB(0, True); make_T(0); shareB(0); inplace0(True)\n"
        "    if self._pa_raw is not None:\n"
        "        _s66, _s67 = self._pa_raw\n"
        "        self.add_scaled(b, T, _s67, _PA_C)\n"
        "        self.lin(b, _s66, _PA_RC)\n"
        "        self.xp(b, p1w, _s66, _s67)\n"
        "        self.lin(b, _s66, _PA_RCI)\n"
        "        if _PA_COUNTS is not None: _PA_COUNTS['hoist_pa_x0'] += 1\n"
        "    drop_T(0); viewB(0, False)"
    )
    src = src.replace(anchor, replacement)
    env = dict(CE.Ext.hoist_block4.__globals__, _PA_C=c_pa, _PA_RC=R_c, _PA_RCI=R_ci, _PA_COUNTS=counts)
    exec(compile(src, '<hoist_block4_pa>', 'exec'), env)
    CE.Ext.hoist_block4 = env['hoist_block4']
