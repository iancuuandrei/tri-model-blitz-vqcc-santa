# SPDX-License-Identifier: Apache-2.0
"""Round 2, Question 1: exact per-event ledger of the scaling/reciprocal/phase service of #47.

Source: interim per-path ledgers inside evidence.zip (327,654-gate build; the release differs by the 185
six-bit reciprocal bodies, 20 -> 19 T).  Events are identified by the source line of fwalk_unified
(polarized_gf16_kernels.py) and by its recursion depth (number of line-1227 frames) for the converter,
by synthesis_slots.csv for the closings, and by the archived family names for extraction.

Reference prices:
  actual        static T in the ledger
  wide          the same event with the unconstrained-scratch kernels of the 4,547-T package
                (COMPILER_ARCHITECTURE_DOSSIER.md table: per-site credits and the Q each needs)
  block bound   SERVICE_BOUND.md, proven only for the synthesis closing (206 against 321 on the value path)

Run:  python -I -B s7_service_ledger.py [path-to-evidence.zip]
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fable_common as fc

import collections
import csv
import io
import re
import zipfile

DEFAULT_ZIP = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_astra_wave11_q889_sub303b\evidence.zip"
R0 = 1.191260464812

# fwalk_unified source lines -> (event, class)
FORWARD = {
    1195: ("E1  q <- q/r                     (1 word, own reciprocal)", "service"),
    1207: ("E2  (q,h0,h1) <- ./c'            (3 words, one reciprocal)", "service"),
    1250: ("E3  q <- q*c'                    (product, erasure deferred)", "service"),
    1308: ("E4  q <- q*r ; (h0,h1) <- ./q    (1 product + 2 words, one reciprocal)", "service"),
    1198: ("lift c += r*B                   (locator, down)", "locator lift"),
    1255: ("lift c += r*B                   (locator, up)", "locator lift"),
    1243: ("lift e += q*c                   (locator, up)", "locator lift"),
    1223: ("lift e += q*c                   (locator, down, levels 4-7)", "locator lift"),
    1216: ("lift (low0,low1,e) += (h,q)*c   (polarized three-row, levels 0-3)", "mixed lift"),
    1221: ("lift low += h*c                 (payload, levels 4-7)", "payload lift"),
    1244: ("cross interpolation", "payload lift"),
    1165: ("centre leaf (8 frames + scalar division)", "leaf"),
}
FUSED0 = {1273, 1276, 1277, 1287, 1289, 1290, 1298}
RETURN = {
    1189: ("E5  (h0,h1) <- .*q ; q <- q/r    (level 0, fused)", "service"),
    1192: ("E5  (h0,h1) <- .*q ; q <- q/r    (2 products + 1 word division + child phase)", "service"),
    1205: ("E6  q <- q/c'                    (1 word, own reciprocal)", "service"),
    1248: ("E7  (q,h0,h1) <- .*c'            (3 products + quotient phase 219)", "service"),
    1259: ("E8  q <- q*r                     (1 product + quotient phase 219)", "service"),
    1198: ("lift c += r*B                   (locator, down)", "locator lift"),
    1255: ("lift c += r*B                   (locator, up)", "locator lift"),
    1212: ("lift e += q*c                   (locator, down)", "locator lift"),
    1237: ("lift e += q*c                   (locator, up, levels 4-7)", "locator lift"),
    1234: ("lift (low0,low1,e) += (h,q)*c   (polarized three-row, levels 0-3)", "mixed lift"),
    1240: ("lift low += h*c                 (payload, levels 4-7)", "payload lift"),
    1211: ("cross interpolation", "payload lift"),
    1165: ("centre leaf (8 frames + scalar restoration)", "leaf"),
}
# wide-kernel package, per site: (sites, credit per site, Q needed)
WIDE = {
    "GF24 deferred reciprocal": (58, 14, 901),
    "GF12 deferred reciprocal": (40, 7, 899),
    "Hermite return cell": (8, 106, 901),
    "streamed quotient phase": (32, 45, 901),          # 8 of the 32 fit at 900
    "synthesis closing": (33, 29, 901),
    "retained-child phase": (14, 15, 894),
}


def frames(path):
    out = []
    for s in path.split(" > "):
        m = re.match(r"(.*?):(\d+)/(.*)", s)
        if m:
            out.append((m.group(1).replace("\\", "/").split("/")[-1], int(m.group(2)), m.group(3)))
    return out


def read_csv(z, name):
    with z.open(name) as fh:
        return list(csv.DictReader(io.TextIOWrapper(fh, encoding="utf-8")))


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_ZIP
    with zipfile.ZipFile(path) as z:
        rows = read_csv(z, "interim/accounting/charge_paths.csv")
        fam = read_csv(z, "interim/detail/charged-paths.csv")
        slots = read_csv(z, "interim/accounting/synthesis_slots.csv")
        quot = read_csv(z, "interim/accounting/quotient_sites.csv")
    res = {}

    # ------------------------------------------------------------------ S3 walk
    walk = {"converter": collections.Counter(), "converter_return": collections.Counter()}
    other = {"converter": collections.Counter(), "converter_return": collections.Counter()}
    recip = collections.Counter()
    for r in rows:
        st = r["stage"]
        t = int(r["charged_static"])
        fr = frames(r["source_path"])
        if any(n in ("inverse20",) for _, _, n in fr):
            recip[st] += t
        if st not in walk:
            continue
        fw = [i for i, (_, _, n) in enumerate(fr) if n == "fwalk_unified"]
        if fw:
            depth = sum(1 for i in fw if fr[i][1] == 1227)
            line = fr[fw[-1]][1]
            walk[st][(depth, line)] += t
        else:
            names = [n for _, _, n in fr]
            if "final_cells_fused0" in names:
                key = "top traces" if "top_trace" in names else "Hermite cells"
            elif "border_capture" in names:
                key = "outer border"
            elif "scalar" in names or "mul_keep" in names:
                key = "leaf scalar pieces"
            elif not fr:
                key = "lowering adjustment"
            else:
                key = "outer scalar products"
            other[st][key] += t

    def table(stage, mapping, title):
        print(f"\n== S3 {title}: static T per walk level (level 8 = centre leaf)")
        print("   event" + " " * 62 + "".join(f"{f'L{d}':>6s}" for d in range(8)) + "   total")
        tot_class = collections.Counter()
        per_level = collections.Counter()
        fused = [0] * 9
        for (depth, line), t in walk[stage].items():
            if line in FUSED0:
                fused[depth] += t
        lines = sorted({ln for (_, ln) in walk[stage] if ln not in FUSED0},
                       key=lambda ln: (mapping.get(ln, ("zz", "zz"))[1], ln))
        for ln in lines:
            name, cls = mapping.get(ln, (f"line {ln}", "other"))
            vals = [walk[stage].get((d, ln), 0) for d in range(9)]
            if ln == 1308:
                vals[0] += fused[0]          # level 0 uses the fused variant of E4
            tot = sum(vals)
            tot_class[cls] += tot
            if cls == "service":
                for d in range(8):
                    per_level[d] += vals[d]
            shown = vals[:8] if ln != 1165 else [0] * 8
            print(f"   {name:66s}" + "".join(f"{v:6d}" for v in shown) + f"  {tot:6d}")
        print("   " + "service per level".ljust(66) + "".join(f"{per_level[d]:6d}" for d in range(8))
              + f"  {sum(per_level.values()):6d}")
        for k, v in sorted(other[stage].items(), key=lambda kv: -kv[1]):
            print(f"   outside the walk: {k:22s} {v:6d}")
        return tot_class, per_level

    cf, lf = table("converter", FORWARD, "forward")
    cr, lr = table("converter_return", RETURN, "return")
    s3_total = sum(walk["converter"].values()) + sum(other["converter"].values()) \
        + sum(walk["converter_return"].values()) + sum(other["converter_return"].values())
    print(f"\n   S3 static total reconstructed: {s3_total:,} (ledger: 41,979 + 47,364 = 89,343)")
    assert s3_total == 89343
    loc = cf["locator lift"] + cr["locator lift"]
    pay = cf["payload lift"] + cr["payload lift"]
    mix = cf["mixed lift"] + cr["mixed lift"]
    svc = cf["service"] + cr["service"]
    print(f"   walk service (E1..E8)          : {svc:,}  = {svc // 8:,} per level, 16 word-scalings per level")
    print(f"   locator-only lifts             : {loc:,}  (the locator is deflated and restored once per direction)")
    print(f"   payload-only lifts             : {pay:,}  (cross interpolation {walk['converter'][(0,1244)] and sum(v for (d,l),v in walk['converter'].items() if l==1244) * 2:,})")
    print(f"   polarized three-row lifts      : {mix:,}  (payload lows together with the locator word e)")
    # locator-side share of service: E1, E3, E6, E8 fully; the q-word of E2/E7; the q*r product and q/r of E4/E5
    loc_service = sum(walk["converter"].get((d, 1195), 0) + walk["converter"].get((d, 1250), 0)
                      + walk["converter_return"].get((d, 1205), 0) + walk["converter_return"].get((d, 1259), 0)
                      for d in range(8))
    loc_service += 8 * (183 + 99 + 99 + 290)      # q/c' in E2, q*c' in E7, q*r in E4, q/r in E5
    print(f"   locator-side service           : {loc_service:,}  (E1, E3, E6, E8 and the q word of E2, E4, E5, E7)")
    print(f"   => walking the locator down and up twice costs about {loc + loc_service:,} T of the 89,343;"
          f" it never changes the payload.")
    res["s3"] = dict(service=svc, locator_lifts=loc, payload_lifts=pay, mixed_lifts=mix,
                     locator_service=loc_service, per_level_forward=dict(lf), per_level_return=dict(lr))

    # ------------------------------------------------------------------ S2
    s = slots[0]
    comp = [(k, int(s[k])) for k in ("adjoint", "norm12", "conjugate_scales", "norm6", "inv6", "quarter_scales",
                                      "recover_norm6", "guarded_trace")]
    print("\n== S2 closing, per absorbed head (33 slots)")
    print("   forward : 84  = two GF(2^12) products; old head measured, phase paid when it reappears")
    print("   return  : " + " + ".join(f"{v} {k}" for k, v in comp) + f" = {sum(v for _, v in comp)}")
    print("   block bound (SERVICE_BOUND.md, depth-1 blocks, no sharing across blocks): 71 + 33 + 46 + 15 + 6 + 35 = 206")
    print("   against 99 + 42 + 84 + 15 + 21 + 60 = 321 on the same value path; cleanup (15 + 4, less 1) is extra.")
    print("   every block of that bound is a binary-code bound on bilinear circuits; none is known to be attained.")
    res["closing_return"] = sum(v for _, v in comp)

    # ------------------------------------------------------------------ S1
    print("\n== S1 extraction service by family (interim), with per-node price over the 15 carry nodes")
    by = collections.defaultdict(lambda: [0, 0])
    for r in fam:
        if r["stage"] in ("extract", "extract_return"):
            by[r["group"]][r["stage"] == "extract_return"] += int(r["static"])
    lifting = {"Double recurrence", "Single recurrence", "Cubic interpolation", "Swap"}
    s1_service = [0, 0]
    for g, (f, b) in sorted(by.items(), key=lambda kv: -(kv[1][0] + kv[1][1])):
        if g in lifting:
            continue
        s1_service[0] += f
        s1_service[1] += b
        print(f"   {g:40s} forward {f:6d}  return {b:6d}   per node {f / 15:6.1f} / {b / 15:6.1f}")
    print(f"   S1 service incl. carry products: forward {s1_service[0]:,}, return {s1_service[1]:,}")
    res["s1_service"] = s1_service

    # ------------------------------------------------------------------ reciprocal sites
    print("\n== six-bit reciprocal bodies by stage (interim 20 T each)")
    tot_sites = 0
    for st in ("extract", "terminal", "synthesis", "converter", "converter_return", "synthesis_return",
               "terminal_return", "extract_return"):
        n = recip[st] // 20
        tot_sites += n
        print(f"   {st:18s} {n:4d}")
    print(f"   total {tot_sites} narrow sites; quotient-erasure phases: {len(quot)} (16 extract return, 16 converter return)")
    res["narrow_sites"] = tot_sites

    # ------------------------------------------------------------------ what width buys
    print("\n== what unconstrained scratch buys (per-site credits of the wide package; Q each kernel needs)")
    total = 0
    for name, (sites, credit, q) in WIDE.items():
        total += sites * credit
        print(f"   {name:28s} {sites:3d} sites x {credit:3d} T = {sites * credit:5d} T   needs Q = {q}")
    assert total == 4547
    service = 88279
    print(f"   total {total:,} T = {100 * total / service:.1f}% of the 88,279-T service; all of it needs Q >= 893, most 901.")
    t47 = 326578.200456
    need = t47 * (1 - (889 / 901) ** 2)
    print(f"   going from 889 to 901 qubits must save {need:,.0f} T to break even, so the package loses"
          f" {need - total:,.0f} T-equivalent net.")
    print("\n== harvest summary for the service budget")
    print("   at Q = 889 : converter leaf -63 charged (#53, re-verified in s11); #49 service items -545 (273 + 168 + 104);")
    print("                six-bit reciprocal 19 -> 15 would be -772 over 193 sites, no circuit known (s8).")
    print("   closing 339 -> 206 : not harvestable; 206 is a sum of bilinear code bounds, 29 T/slot is all width buys.")
    print("   S3 -4,307 vs the public reference: 538 T per walk level, the size of one event of type E4, E5 or E7.")
    print("   Our own ledger contains no removable event of that size: each of E1..E8 changes a word that a later")
    print("   lift or the scan reads.")
    fc.finish(res, "s7_service_ledger.json")


if __name__ == "__main__":
    main()
