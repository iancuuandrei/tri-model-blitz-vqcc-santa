# SPDX-License-Identifier: Apache-2.0
"""Q1/Q2: exact decomposition of the #47 Toffoli ledger (read-only, from evidence.zip CSV/JSON members).

Reads only small text members of evidence.zip (never dqi.kmb).  Numbers labelled "release" are the
RESULTS.md stage table of the 327,469-gate release; numbers labelled "interim" are the per-family
asymmetry ledgers of the preceding 327,654-gate build (same schedule, 185 more reciprocal gates).
Run:  python -I -B s2_ledger47.py [path-to-evidence.zip]
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fable_common as fc

import csv
import io
import json
import zipfile

DEFAULT_ZIP = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_astra_wave11_q889_sub303b\evidence.zip"

# RESULTS.md "Stage reconciliation" table of the release (static, five-draw engine mean).
RELEASE = {
    "extract": (55558, 55558.000000), "terminal": (6347, 6347.000000), "synthesis": (27720, 27720.000000),
    "converter": (41956, 41956.000000), "chien": (44031, 43993.787463),
    "converter_return": (47324, 47141.218447), "synthesis_return": (36102, 36099.939891),
    "terminal_return": (7747, 7357.013180), "extract_return": (60684, 60405.266205),
}
T_LEN, N_SYN = 35, 70
MUL12 = 42


def read_csv(z, name):
    with z.open(name) as fh:
        return list(csv.DictReader(io.TextIOWrapper(fh, encoding="utf-8")))


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_ZIP
    res = {}
    with zipfile.ZipFile(path) as z:
        pairs = read_csv(z, "interim/accounting/stage_pairs.csv")
        ext = read_csv(z, "interim/detail/extract-asymmetry.csv")
        conv = read_csv(z, "interim/detail/converter-asymmetry.csv")
        slots = read_csv(z, "interim/accounting/synthesis_slots.csv")
        quot = read_csv(z, "interim/accounting/quotient_sites.csv")
        stages = json.loads(z.read("interim/stack/stages.json"))
        sites = json.loads(z.read("receipts/multiplication-sites-19.json"))
        scan = json.loads(z.read("interim/stack/trace_scan.json"))

    # ------------------------------------------------------------------ headline (release)
    st = {k: v[0] for k, v in RELEASE.items()}
    mn = {k: v[1] for k, v in RELEASE.items()}
    fwd = ["extract", "terminal", "synthesis", "converter"]
    f_static = sum(st[s] for s in fwd)
    r_static = sum(st[s + "_return"] for s in fwd)
    f_mean = sum(mn[s] for s in fwd)
    r_mean = sum(mn[s + "_return"] for s in fwd)
    total_static = f_static + r_static + st["chien"]
    total_mean = f_mean + r_mean + mn["chien"]
    print("== release ledger (#47, Q = 889)")
    print(f"   forward decode+convert  static {f_static:7d}   mean {f_mean:12.3f}")
    print(f"   scan                    static {st['chien']:7d}   mean {mn['chien']:12.3f}")
    print(f"   return                  static {r_static:7d}   mean {r_mean:12.3f}")
    print(f"   total                   static {total_static:7d}   mean {total_mean:12.3f}")
    print("   stage          fwd     ret(static)  ret(mean)   premium(static)  premium(mean)")
    prem_s = prem_m = 0
    for s in fwd:
        ds, dm = st[s + "_return"] - st[s], mn[s + "_return"] - mn[s]
        prem_s += ds
        prem_m += dm
        print(f"   {s:10s} {st[s]:7d}   {st[s + '_return']:7d}     {mn[s + '_return']:10.1f}   {ds:8d}        {dm:10.1f}")
    print(f"   return premium: static {prem_s}, mean {prem_m:.1f}")
    res["release"] = dict(forward_static=f_static, return_static=r_static, scan_static=st["chien"],
                          total_static=total_static, total_mean=total_mean, premium_static=prem_s,
                          premium_mean=prem_m)

    # ------------------------------------------------------------------ (a)/(b)/(c) decomposition
    key_eq = st["extract"] + st["terminal"] + st["synthesis"]
    bm_lo, bm_hi = T_LEN * T_LEN * MUL12, 2 * T_LEN * T_LEN * MUL12
    print("\n== overhead decomposition against classical multiplication counts (42 Toffoli per GF(2^12) product)")
    print(f"   classical key equation, t^2 .. 2t^2 products : {bm_lo:,} .. {bm_hi:,} T")
    print(f"   #47 forward key equation (extract+terminal+synthesis) : {key_eq:,} T "
          f"= {key_eq / MUL12:.0f} product-equivalents = {key_eq / MUL12 / T_LEN ** 2:.2f} t^2")
    print(f"   #47 forward converter (N = Omega/Lambda' mod Lambda)  : {st['converter']:,} T "
          f"= {st['converter'] / MUL12 / T_LEN ** 2:.2f} t^2")
    print(f"   scan (4,026 zero tests)                               : {st['chien']:,} T")
    a_alg = key_eq - bm_hi
    print(f"   (a) algorithm/representation: forward key equation is {a_alg:+,} T relative to 2t^2 products;")
    print(f"       the representation cost is the converter, {st['converter']:,} T forward.")
    print(f"   (b) reversibility: mirror of the forward pass {f_static:,} T  +  MBUC return premium "
          f"{prem_s:,} T static ({prem_m:,.0f} mean).")
    width_tax = total_mean * (1 - (840 / 889) ** 2)
    print(f"   (c) register pressure: 49 ancillas multiply the score by (889/840)^2 = {(889 / 840) ** 2:.5f},")
    print(f"       i.e. {width_tax:,.0f} T-equivalent; every stage peaks at 889:")
    for row in stages:
        if row["peak"] >= 865:
            print(f"         {row['stage']:17s} entry {row['entry']} peak {row['peak']} exit {row['exit']}")
    shares = dict(forward_key_equation=key_eq, forward_converter=st["converter"], scan=st["chien"],
                  mirror=f_static, premium=prem_s)
    tot = sum(shares.values())
    assert tot == total_static, (tot, total_static)
    print("   exact static partition:", ", ".join(f"{k} {v:,} ({100 * v / tot:.1f}%)" for k, v in shares.items()))
    res["partition"] = shares
    res["width_tax_T"] = width_tax

    # ------------------------------------------------------------------ mechanism of the return premium (interim)
    print("\n== where the return premium comes from (interim per-family ledgers)")
    for row in pairs:
        print(f"   {row['stage']:10s} forward {int(row['forward_static']):6d}  return {int(row['reverse_static']):6d}"
              f"  premium {int(row['static_difference']):5d}  (conditioned gates on return: {row['reverse_conditional']})")
    prem_interim = sum(int(r["static_difference"]) for r in pairs)
    print(f"   interim premium total {prem_interim}")

    # synthesis: one closing per absorbed head
    f_close = set(int(s["forward"]) - int(s["point_products"]) for s in slots)
    r_close = set(int(s["return_total"]) - int(s["point_products"]) for s in slots)
    extra = sum(int(s["extra_static"]) for s in slots)
    body = sum(int(s["point_products"]) for s in slots)
    print(f"   synthesis: {len(slots)} head slots; lifting body {body:,} T each way (sum r*42);")
    print(f"     forward closing {sorted(f_close)} T (two in-place products, old head measured, debt deferred);")
    print(f"     return closing {sorted(r_close)} T (99 conjugate + 42 norm + 84 scales + 15+20+60+15 GF(64) tower + 4);")
    print(f"     premium {extra:,} = {len(slots)} x {extra // len(slots)}")
    assert len(f_close) == 1 and len(r_close) == 1
    res["synthesis"] = dict(slots=len(slots), body=body, forward_closing=f_close.pop(), return_closing=r_close.pop(),
                            premium=extra)

    def families(rows, title):
        print(f"   {title}: family, forward, return, extra")
        lifting = service_f = service_r = 0
        for r in sorted(rows, key=lambda r: -abs(float(r["extra_return"]))):
            f, b = int(r["forward_static"]), int(r["return_static"])
            sym = f == b and f > 0
            if sym:
                lifting += f
            else:
                service_f += f
                service_r += b
            print(f"     {r['family']:44s} {f:6d} {b:6d} {b - f:+6d}  {'symmetric lifting' if sym else 'scaling/phase service'}")
        return lifting, service_f, service_r

    le, sfe, sre = families(ext, "extract")
    lc, sfc, src = families(conv, "converter")
    print(f"   extract  : symmetric lifting {le:,} each way; service forward {sfe:,}, return {sre:,}")
    print(f"   converter: symmetric lifting {lc:,} each way; service forward {sfc:,}, return {src:,}")
    n_q = len(quot)
    red = sum(int(r["reduction"]) for r in quot)
    print(f"   quotient-erasure phases on return: {n_q} sites at {quot[0]['streamed']} T (parent {quot[0]['parent']})"
          f" = {n_q * int(quot[0]['streamed']):,} T; none exists on the forward pass")
    res["extract"] = dict(lifting=le, service_forward=sfe, service_return=sre)
    res["converter"] = dict(lifting=lc, service_forward=sfc, service_return=src)
    res["quotient_phase_sites"] = n_q

    # lifting vs service over the whole decode (interim numbers)
    synth_body = body
    lifting_total = 2 * (le + lc + synth_body)
    term = [r for r in pairs if r["stage"] == "terminal"][0]
    service_total = (sfe + sre) + (sfc + src) + (int(term["forward_static"]) + int(term["reverse_static"])) \
        + res["synthesis"]["forward_closing"] * len(slots) + res["synthesis"]["return_closing"] * len(slots)
    inter_total = sum(int(r["forward_static"]) + int(r["reverse_static"]) for r in pairs)
    print(f"\n== lifting versus scaling service (interim decode total {inter_total:,} T without scan)")
    print(f"   symmetric lifting steps (zero scratch, bilinear-rank bound) : {lifting_total:,} T "
          f"({100 * lifting_total / inter_total:.1f}%)")
    print(f"   scaling / inversion / phase service incl. terminal          : {service_total:,} T "
          f"({100 * service_total / inter_total:.1f}%)")
    assert lifting_total + service_total == inter_total, (lifting_total + service_total, inter_total)
    res["lifting_total"] = lifting_total
    res["service_total"] = service_total

    # ------------------------------------------------------------------ multiplier census and amortisation
    tot_sites = sites["total"]
    k12, l24, al, jb, pair = (tot_sites[k] for k in ("K12", "L24", "aligned", "jointB", "paired62"))
    print("\n== multiplier census (release): raw quantum products before lowering")
    print(f"   2,935 GF(2^12) products x42 = {k12 * 42:,};  516 GF(2^24) products x99 = {l24 * 99:,};"
          f"  360 aligned x166 = {al * 166:,};  26 joint x186 = {jb * 186:,}")
    covered = k12 * 42 + l24 * 99 + al * 166 + jb * 186
    print(f"   these four classes cover {covered:,} of {total_static - st['chien']:,} decode T "
          f"({100 * covered / (total_static - st['chien']):.1f}%); the rest is reciprocals, phases, traces, swaps")
    res["census_cover"] = covered
    pts = scan["point_tests"]
    print("\n== amortised cost per scanned position (4,026 points)")
    for label, v in (("zero test", st["chien"]), ("converter + return", st["converter"] + st["converter_return"]),
                     ("key equation + return", key_eq + r_static - st["converter_return"])):
        print(f"   {label:22s} {v / pts:7.2f} T/position")
    res["per_position"] = dict(scan=st["chien"] / pts,
                               converter=(st["converter"] + st["converter_return"]) / pts)
    fc.finish(res, "s2_ledger47.json")


if __name__ == "__main__":
    main()
