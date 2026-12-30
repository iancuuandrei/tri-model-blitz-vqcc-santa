# SPDX-License-Identifier: Apache-2.0
"""Algorithmic LEGO Recombinator & Conditional-Failure Auto-Reopener for VQCC Chemistry (v3 — Post-Council-2 Dual-Blind-Reviewed)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1

ROOT = Path(__file__).resolve().parent
ARCH = ROOT / "DISCOVERY_ARCHIVE"


def score_shape(R: int, B: int, C: int, ccx_pass: float, lam: float = 46.9295, J: int = 5, brot: int = 7) -> dict:
    m = SpinFreeData_V1(R=R, B=B, C=C, N=76, chi=10, beta=brot)
    t_nl = m.outer_state_prep() + m.inner_state_prep() + m.givens_rotations()
    oq = m.outer_state_prep_qubit_cost()
    iq = m.inner_state_prep_qubit_cost()
    A = 76 + R * B
    sel = (A - 1).bit_length()
    Q = oq["persistent"] + iq["persistent"] + J * brot + max(oq["temporary"], iq["temporary"], 128 - sel - J * brot)
    t_walk = t_nl + 2.0 * ccx_pass
    return {"shape": f"{R}/{B}/{C}", "A": A, "Q": Q, "T_nl": t_nl, "CCX_pass": ccx_pass, "lambda_eff": lam, "score_M": round(lam * Q * t_walk / 1e6, 3)}


def main() -> None:
    disc_files = sorted(ARCH.glob("D-CHEM-*.json"))
    discs = {json.loads(p.read_text(encoding="utf-8"))["discovery_id"]: json.loads(p.read_text(encoding="utf-8")) for p in disc_files}
    graph = json.loads((ROOT / "COMPATIBILITY_GRAPH.json").read_text(encoding="utf-8"))
    failures = json.loads((ROOT / "CONDITIONAL_FAILURES.json").read_text(encoding="utf-8"))["entries"]

    req_keys = {"discovery_id", "title", "status_tag", "parent_experiment_passed", "component", "requires", "provides", "incompatible_with", "relaxes_assumptions", "resource_delta", "assumptions", "evidence", "counterexamples", "implementation_patch", "reproduction_command", "unresolved_questions"}
    for did, d in discs.items():
        missing = req_keys - set(d.keys())
        assert not missing, f"{did} missing {missing}"

    all_provides = {}
    all_relaxes = {}
    for did, d in discs.items():
        for p in d["provides"]:
            all_provides.setdefault(p, []).append(did)
        for r in d["relaxes_assumptions"]:
            all_relaxes.setdefault(r, []).append(did)

    reopened = []
    for f in failures:
        triggers = []
        for cond in f["reopen_if"]:
            if cond in all_provides:
                triggers.extend([(cond, did) for did in all_provides[cond]])
        for assump in f["assumptions"]:
            if assump in all_relaxes:
                triggers.extend([(f"relaxes:{assump}", did) for did in all_relaxes[assump]])
        if triggers:
            reopened.append({"failure_id": f["failure_id"], "summary": f["summary"], "triggers": sorted(set(triggers))})

    conflicts = {(e["a"], e["b"]) for e in graph["edges"] if e["kind"] == "Conflicting"}
    conflicts |= {(b, a) for a, b in conflicts}
    synergies = {(e["a"], e["b"]): e["note"] for e in graph["edges"] if e["kind"] == "Synergistic"}
    synergies |= {(b, a): v for (a, b), v in list(synergies.items())}

    candidate_stacks = [
        {
            "name": "STACK-0 (CERTIFIED #89): 11/127/37 + 8x m=22 pure-M16 + 5+5+5",
            "tier": "CERTIFIED_BASELINE",
            "bricks": ["D-CHEM-0001", "D-CHEM-0003", "D-CHEM-0004", "D-CHEM-0017"],
            "projection": score_shape(11, 127, 37, ccx_pass=3817, lam=46.9295),
            "note": "3/3 Official WSL CERTIFIED at 267,477,822.73 (peak RSS 933.41 MiB, 26.59 MiB margin)."
        },
        {
            "name": "STACK-1A-REV (LIVE IN #94): 11/127/37 Row-Independent L=15 P_LSB + Planted Pure-High + odd_m20 (218/202/186 CCX, +0 patch or surgical fb=2)",
            "tier": "ACTIVE_GPU94_PRIMARY",
            "bricks": ["D-CHEM-0001", "D-CHEM-0003", "D-CHEM-0004", "D-CHEM-0005", "D-CHEM-0010", "D-CHEM-0017", "D-CHEM-0019", "D-CHEM-0020", "D-CHEM-0024"],
            "projection": score_shape(11, 127, 37, ccx_pass=3061, lam=46.922),
            "note": "ZERO 4-row bank parity coupling! Verified 15-loader proofs in #94: B2_14 = 3,061 CCX (238.7M) & M1_14 = 3,292 CCX (247.5M); surgical fb=2 (+13..+18 CCX) cures e1 if needed."
        },
        {
            "name": "STACK-1B-HYBRID (DISJOINT TERMINAL HYBRID): #89 + 2x183 Disjoint L=12 (#93) + 132-CCX Terminal (#92) + odd_m20",
            "tier": "VERIFIED_HYBRID_CASH",
            "bricks": ["D-CHEM-0001", "D-CHEM-0003", "D-CHEM-0004", "D-CHEM-0006", "D-CHEM-0007", "D-CHEM-0010", "D-CHEM-0017", "D-CHEM-0020", "D-CHEM-0026", "D-CHEM-0028", "D-CHEM-0029"],
            "projection": score_shape(11, 127, 37, ccx_pass=3620, lam=46.922),
            "note": "All pieces already individually ALL-GREEN verified on raw FCIDUMP (#92 132-CCX, #93 2x183 disjoint, #89 8xm22)."
        },
        {
            "name": "STACK-2B-REV (AUDITED V8-OMEGA SPLIT-L 12,6 SHARED on 11/127/37): 14x SL(12,6) sh r=8 H (188 CCX) + B0 (284 CCX)",
            "tier": "AUDITED_V8_SPLITL_12_6",
            "bricks": ["D-CHEM-0001", "D-CHEM-0002", "D-CHEM-0003", "D-CHEM-0004", "D-CHEM-0005", "D-CHEM-0006", "D-CHEM-0007", "D-CHEM-0010", "D-CHEM-0013", "D-CHEM-0015", "D-CHEM-0016", "D-CHEM-0019", "D-CHEM-0020", "D-CHEM-0021", "D-CHEM-0022", "D-CHEM-0024"],
            "projection": score_shape(11, 127, 37, ccx_pass=2916, lam=46.9295),
            "note": "Audit-clean arithmetic (284 + 14x188 = 2,916 CCX -> 233.23M; 12x188+826=3,082 -> 239.54M; SL 7,6 free-7th-mode 14x149+284=2,370 -> 212.47M). Pending GPU SHL320 convergence."
        },
        {
            "name": "STACK-2D-NONSEP (REOPENED 28/63/24 Q=390 via D-CHEM-0026): Non-Separated (u^q)(v^p) 2-Bank/CCX Compiler (247 CCX/loader) on PROVEN 7-Bit Shape!",
            "tier": "REOPENED_PROVEN_B63_NONSEP",
            "bricks": ["D-CHEM-0001", "D-CHEM-0002", "D-CHEM-0005", "D-CHEM-0010", "D-CHEM-0016", "D-CHEM-0018", "D-CHEM-0019", "D-CHEM-0024", "D-CHEM-0026"],
            "projection": score_shape(28, 63, 24, ccx_pass=3705, lam=46.9276),
            "note": "ZERO shape-capacity risk (28/63/24 ALREADY passed cold 7-bit at 19.01 mHa in #60!) + Q=390 (-15 Q) + T_nl=5,885 (-554 T) + D-CHEM-0026 breaks 4,875-CCX separated LB by -1,170 CCX -> 243.13M at 247 CCX/loader (sub-230M with P_LSB)!"
        },
        {
            "name": "STACK-REJECTED-A1 (CLOSED BY #92): D-CHEM-0025 A1 Sign-Twist Templates (124.12 mHa Wall)",
            "tier": "REJECTED_CONFLICT_CONTROL",
            "bricks": ["D-CHEM-0025", "D-CHEM-0028"],
            "projection": score_shape(11, 127, 37, ccx_pass=1660, lam=46.9295),
            "note": "Auto-flagged Conflicting: #92 proved 256/128 templates x unconstrained signs + exact PSD recovery stalls at 124.12/206.52 mHa (span floor 54.41 mHa)."
        },
        {
            "name": "STACK-REJECTED-SHAPES (CLOSED BY #91): Uncharted B=16/47/63/95 Low-RC Shapes (14.74-189.12 mHa)",
            "tier": "REJECTED_CONFLICT_CONTROL",
            "bricks": ["D-CHEM-0001", "D-CHEM-0023"],
            "projection": score_shape(22, 63, 26, ccx_pass=2600, lam=46.88),
            "note": "Auto-flagged Conflicting: #91 (26 cold replays) proved 87/16/5 (126.2), 28/47/28 (22.67), 22/63/26 (17.84), 15/95/29 (14.74) all miss 13 mHa continuous gate."
        },
        {
            "name": "STACK-REJECTED-SEP28 (CLOSED BY C1 PISTA B): 28/63/24 under Separated 4+7",
            "tier": "REJECTED_CONFLICT_CONTROL",
            "bricks": ["D-CHEM-0004", "D-CHEM-0018"],
            "projection": score_shape(28, 63, 24, ccx_pass=4875, lam=46.93),
            "note": "Auto-flagged Conflicting: separated 4+7 lower bound on A=1,840 is 4,875 CCX = 286.16M > 267.48M (reopened ONLY via D-CHEM-0026 non-separated compiler!)."
        }
    ]

    evaluated = []
    for st in candidate_stacks:
        bs = st["bricks"]
        found_conflicts = []
        found_synergies = []
        for i in range(len(bs)):
            for j in range(i + 1, len(bs)):
                if (bs[i], bs[j]) in conflicts:
                    found_conflicts.append((bs[i], bs[j]))
                if (bs[i], bs[j]) in synergies:
                    found_synergies.append({"pair": [bs[i], bs[j]], "note": synergies[(bs[i], bs[j])]})
        st_out = dict(st)
        st_out["conflicts"] = found_conflicts
        st_out["synergy_count"] = len(found_synergies)
        st_out["valid"] = len(found_conflicts) == 0
        evaluated.append(st_out)

    out = {
        "schema": "recombination_report_v3_post_council_02",
        "total_discoveries": len(discs),
        "stepping_stones_from_failed_runs": [did for did, d in discs.items() if not d["parent_experiment_passed"]],
        "auto_reopened_failures": reopened,
        "ranked_lego_stacks": evaluated,
    }
    (ROOT / "RECOMBINATION_REPORT.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"VERIFIED {len(discs)} LEGO bricks ({len(out['stepping_stones_from_failed_runs'])} from failed runs).")
    print(f"AUTO-REOPENED {len(reopened)} conditional failures:")
    for r in reopened:
        print(f"  - {r['failure_id']}: {len(r['triggers'])} triggers -> {[t[1] for t in r['triggers'][:4]]}")
    print("RANKED LEGO STACKS:")
    for s in evaluated:
        p = s["projection"]
        print(f"  [{s['tier']}] valid={s['valid']} syn={s['synergy_count']:2d} | {p['shape']} Q={p['Q']} Tnl={p['T_nl']} CCX={p['CCX_pass']:.0f} -> {p['score_M']:.2f}M | {s['name']}")


if __name__ == "__main__":
    main()
