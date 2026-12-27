# SPDX-License-Identifier: Apache-2.0
"""Emit an XAG (from tools/xagsyn.py / xagbdd.py) as gates (own code).

compute(c, circ, ins, target, temps): target ^= f(ins). ins[j] = (wire, neg). Each AND gate output goes to a
fresh temp (one Toffoli); linear forms with more than one wire are formed on a transient wire from the pool (CNOTs).
After the output is formed, the gate temps are erased by X-measurement with a CZ fix-up on the re-formed gate
inputs (no Toffoli).
erase(c, circ, ins, w, temps): erase a wire w that holds f(ins): X-measure it, apply (-1)^(m f) through the XAG
(gates recomputed on temps, output parity applied as Z / CZ-free fix-ups), then erase the temps.
"""
from __future__ import annotations


def _lin_terms(L, ins, gw):
    k = L['c']
    ws = []
    for j in range(len(ins)):
        if L['a'][j]:
            w, ng = ins[j]
            k ^= ng
            ws.append(w)
    for l in range(len(L['b'])):
        if L['b'][l]:
            ws.append(gw[l])
    out = []
    for w in ws:
        if w in out:
            out.remove(w)
        else:
            out.append(w)
    return k, out


def _form(c, k, ws):
    """returns (literal, transient wire or None). literal = ('const', k) or (wire, neg)."""
    if not ws:
        return ('const', k), None
    if len(ws) == 1:
        return (ws[0], k), None
    t = c.alloc1()
    for w in ws:
        c.cx(w, t)
    return (t, k), (t, ws)


def _unform(c, tr):
    if tr is None:
        return
    t, ws = tr
    for w in ws:
        c.cx(w, t)
    c.release([t])


def _and_into(c, la, lb, t):
    if la[0] == 'const' or lb[0] == 'const':
        ka = la[1] if la[0] == 'const' else None
        kb = lb[1] if lb[0] == 'const' else None
        if ka == 0 or kb == 0:
            return
        other = lb if la[0] == 'const' else la
        if other[0] == 'const':
            if other[1]:
                c.x(t)
            return
        c.cx(other[0], t)
        if other[1]:
            c.x(t)
        return
    if la[1]:
        c.x(la[0])
    if lb[1]:
        c.x(lb[0])
    c.ccx(la[0], lb[0], t)
    if la[1]:
        c.x(la[0])
    if lb[1]:
        c.x(lb[0])


def _cz_lits(c, la, lb, m):
    if la[0] == 'const' or lb[0] == 'const':
        ka = la[1] if la[0] == 'const' else None
        kb = lb[1] if lb[0] == 'const' else None
        if ka == 0 or kb == 0:
            return
        other = lb if la[0] == 'const' else la
        if other[0] == 'const':
            if other[1]:
                c.neg(c=m)
            return
        c.z(other[0], c=m)
        if other[1]:
            c.neg(c=m)
        return
    a, na = la
    b, nb = lb
    c.cz(a, b, c=m)
    if nb:
        c.z(a, c=m)
    if na:
        c.z(b, c=m)
    if na and nb:
        c.neg(c=m)


def _gates_forward(c, circ, ins, temps):
    gw = []
    for i, (La, Lb) in enumerate(circ['gates']):
        t = temps[i]
        ka, wa = _lin_terms(La, ins, gw)
        kb, wb = _lin_terms(Lb, ins, gw)
        la, tra = _form(c, ka, wa)
        lb, trb = _form(c, kb, wb)
        _and_into(c, la, lb, t)
        _unform(c, trb)
        _unform(c, tra)
        gw.append(t)
    return gw


def _gates_erase(c, circ, ins, temps):
    k = circ['k']
    gw = list(temps[:k])
    for i in range(k - 1, -1, -1):
        La, Lb = circ['gates'][i]
        t = temps[i]
        m = c.hmr(t)
        ka, wa = _lin_terms(La, ins, gw[:i])
        kb, wb = _lin_terms(Lb, ins, gw[:i])
        la, tra = _form(c, ka, wa)
        lb, trb = _form(c, kb, wb)
        _cz_lits(c, la, lb, m)
        _unform(c, trb)
        _unform(c, tra)


def compute(c, circ, ins, target, temps):
    assert len(temps) >= circ['k']
    gw = _gates_forward(c, circ, ins, temps)
    ko, wo = _lin_terms(circ['out'], ins, gw)
    for w in wo:
        c.cx(w, target)
    if ko:
        c.x(target)
    _gates_erase(c, circ, ins, temps)


def erase(c, circ, ins, w, temps):
    m = c.hmr(w)
    gw = _gates_forward(c, circ, ins, temps)
    ko, wo = _lin_terms(circ['out'], ins, gw)
    for x in wo:
        c.z(x, c=m)
    if ko:
        c.neg(c=m)
    _gates_erase(c, circ, ins, temps)
    return m
