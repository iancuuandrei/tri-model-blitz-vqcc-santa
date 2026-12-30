#!/usr/bin/env python3
"""Audit EVERY adder and arithmetic row across all stages of fusion36."""
import json
import sys
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vendor"))

import invsqrt_fc_kit as K
import invsqrt_fc_arith as A
import invsqrt_fc_narrow as NW
from build import make
from oracle import config

# Instrument add, fwd, game_add, hybrid_add, cuccaro_add, _roll5_two_clean, partial_bank
orig_add = A.add
orig_add_gidney = A.add_gidney
orig_fwd = NW.fwd
orig_game_add = NW.game_add
orig_hybrid_add = NW.hybrid_add

events = []

def wrap_add(c, src, tgt, cin=None, force=None):
    st = c.tags[-1][1] if c.tags else "?"
    i0 = len(c.ops)
    free_before = len(c.free)
    live_before = c.live
    res = orig_add(c, src, tgt, cin, force)
    f_ops = c.ops[i0:]
    events.append({
        "kind": "A.add",
        "stage": st,
        "n": len(tgt),
        "tgt": list(tgt),
        "src": list(src),
        "cin": cin,
        "free_in": free_before,
        "live_in": live_before,
        "F_prefix": NW.free_prefix(src, len(tgt), cin),
        "L": max(0, len(tgt) - 2 - NW.free_prefix(src, len(tgt), cin)),
        "gidney_fresh": A.gidney_fresh(src, tgt, cin),
        "fwd_T": c.toffolis_exp(f_ops),
        "rev_T": c.toffolis_exp(c.rev(f_ops)),
    })
    return res

def wrap_fwd(c, src, tgt, cin, *, reserved=None):
    st = c.tags[-1][1] if c.tags else "?"
    i0 = len(c.ops)
    free_before = len(c.free)
    res = orig_fwd(c, src, tgt, cin, reserved=reserved)
    f_ops = c.ops[i0:]
    events.append({
        "kind": "NW.fwd",
        "stage": st,
        "n": len(tgt),
        "tgt": list(tgt),
        "src": list(src),
        "cin": cin,
        "free_in": free_before,
        "F_prefix": NW.free_prefix(src, len(tgt), cin),
        "L": max(0, len(tgt) - 2 - NW.free_prefix(src, len(tgt), cin)),
        "debts_keys": sorted(res.keys()),
        "reserved": sorted(reserved.keys()) if reserved else [],
        "fwd_T": c.toffolis_exp(f_ops),
    })
    return res

def wrap_game_add(c, src, tgt, cin, debts, C, top_phase=None, release=None, settle=None,
                  last_debt=None, branch=True, settle_inner=None):
    st = c.tags[-1][1] if c.tags else "?"
    i0 = len(c.ops)
    res = orig_game_add(c, src, tgt, cin, debts, C, top_phase=top_phase, release=release,
                        settle=settle, last_debt=last_debt, branch=branch, settle_inner=settle_inner)
    ops = c.ops[i0:]
    F = NW.free_prefix(src, len(tgt), cin)
    L = max(0, len(tgt) - 2 - F)
    events.append({
        "kind": "NW.game_add",
        "stage": st,
        "n": len(tgt),
        "src": list(src),
        "cin": cin,
        "C": C,
        "F_prefix": F,
        "L": L,
        "top_phase": str(top_phase),
        "last_debt": last_debt is not None,
        "branch": branch,
        "settle_inner": settle_inner is not None,
        "plan_cost": NW.plan(L, C)[1],
        "emitted_T": c.toffolis_exp(ops),
        "has_ccz": sum(1 for o in ops if o[0] == "CCZ"),
        "has_credit": sum(1 for o in ops if o[0] == "CREDIT"),
        "has_candc": sum(1 for o in ops if o[0] == "CANDC"),
    })
    return res

def wrap_hybrid_add(c, src, tgt, cin, debts, C):
    st = c.tags[-1][1] if c.tags else "?"
    i0 = len(c.ops)
    res = orig_hybrid_add(c, src, tgt, cin, debts, C)
    ops = c.ops[i0:]
    events.append({
        "kind": "NW.hybrid_add",
        "stage": st,
        "n": len(tgt),
        "src": list(src),
        "cin": cin,
        "C": C,
        "emitted_T": c.toffolis_exp(ops),
    })
    return res

A.add = wrap_add
NW.fwd = wrap_fwd
NW.game_add = wrap_game_add
NW.hybrid_add = wrap_hybrid_add

coef = config("root")
coef.setdefault("complement", False)
c, data = make(coef, "root")

print("=== STAGE SUMMARY ===")
for nm, entry, peak, f, r in data["stages"]:
    print(f"  {nm:10s} entry={entry:2d} peak={peak:2d} fwd={f:6.2f} rev={r:6.2f} tot={f+r:6.2f}")

print(f"\n=== ALL A.add CALLS ({sum(1 for e in events if e['kind']=='A.add')}) ===")
for e in events:
    if e["kind"] == "A.add":
        print(f"  [{e['stage']:7s}] n={e['n']:2d} F={e['F_prefix']} L={e['L']:2d} fresh={e['gidney_fresh']:2d} free={e['free_in']:2d} cin={str(e['cin']):4s} fwd={e['fwd_T']:5.2f} rev={e['rev_T']:5.2f} src={e['src']}")

print(f"\n=== ALL NW.game_add CALLS ({sum(1 for e in events if e['kind']=='NW.game_add')}) ===")
for e in events:
    if e["kind"] == "NW.game_add":
        extra = e['emitted_T'] - (e['L'] + 1)
        print(f"  [{e['stage']:7s}] n={e['n']:2d} F={e['F_prefix']} L={e['L']:2d} C={e['C']:2d} cin={str(e['cin']):4s} T={e['emitted_T']:6.2f} (L+1={e['L']+1}, ovh={extra:+.2f}) ccz={e['has_ccz']} cred={e['has_credit']} candc={e['has_candc']} top={e['top_phase']} br={e['branch']} src[:4]={e['src'][:4]}")

print(f"\n=== ALL NW.hybrid_add CALLS ({sum(1 for e in events if e['kind']=='NW.hybrid_add')}) ===")
for e in events:
    if e["kind"] == "NW.hybrid_add":
        print(f"  [{e['stage']:7s}] n={e['n']:2d} C={e['C']:2d} cin={str(e['cin']):4s} T={e['emitted_T']:6.2f} src={e['src']}")

print(f"\n=== ALL c.rows ({len(c.rows)}) ===")
for idx, r in enumerate(c.rows):
    st, tgt, src, cin, ffree, rC, fT, rT = r
    F = NW.free_prefix(src, len(tgt), cin)
    L = max(0, len(tgt) - 2 - F)
    ovh = rT - fT
    print(f"  #{idx:2d} [{st:7s}] n={len(tgt):2d} F={F} L={L:2d} free={ffree:2d} C={rC:2d} cin={str(cin):4s} fT={fT:5.2f} rT={rT:6.2f} diff={ovh:+6.2f} src[:3]={src[:3]}")

# Save full row inventory JSON for later reference
(ROOT / "row_inventory.json").write_text(json.dumps({
    "stages": data["stages"],
    "events": events,
    "c_rows": c.rows,
}, indent=2))
